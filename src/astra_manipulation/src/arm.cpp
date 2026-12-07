#include "arm.hpp"

#include <cmath>
#include <numbers>

namespace astra {
namespace {

constexpr double kBaseX = -0.080;
constexpr double kShoulderZ = 0.1775;
constexpr double kUpperX = 0.024;
constexpr double kUpperZ = 0.128;
constexpr double kFore = 0.124;
constexpr double kHand = 0.126;
constexpr double kPadHalfLength = 0.0208;
constexpr double kPadHalfHeight = 0.012;
constexpr double kFingerX = 0.0817;
constexpr double kFingerY = 0.021;

const double kUpper = std::hypot(kUpperX, kUpperZ);
const double kOffset = std::atan2(kUpperX, kUpperZ);

struct Local {
  double x, y, z, r;
};

const Local kLink3[] = {{0.0, 0.0, 0.0, 0.024},   {0.005, 0.0, 0.03, 0.022}, {0.01, 0.0, 0.055, 0.022},
                        {0.015, 0.0, 0.08, 0.022}, {0.02, 0.0, 0.105, 0.022}, {0.024, 0.0, 0.128, 0.024}};
const Local kLink4[] = {{0.03, 0.0, 0.0, 0.022}, {0.06, 0.0, 0.0, 0.022}, {0.09, 0.0, 0.0, 0.022},
                        {0.12, 0.0, 0.0, 0.022}};
const Local kLink5[] = {{0.0, 0.0, 0.0, 0.024},       {0.03, 0.0, 0.0, 0.024},    {0.06, 0.0, 0.0, 0.024},
                        {0.027, 0.0, 0.055, 0.02},     {0.041, -0.0325, 0.0676, 0.017}, {0.041, 0.0, 0.0676, 0.017},
                        {0.041, 0.0325, 0.0676, 0.017}};
const Local kFinger[] = {{0.012, -0.002, 0.0, 0.015}, {0.028, -0.0012, 0.0, 0.01}, {0.044, -0.0012, 0.0, 0.01},
                         {0.058, -0.0012, 0.0, 0.01}};

}

Arm::Arm(const Joints& lower, const Joints& upper) : lower_(lower), upper_(upper) {}

double Arm::Azimuth(const Point& p) const { return std::atan2(p.y, p.x - kBaseX); }

double Arm::Radius(const Point& p) const { return std::hypot(p.x - kBaseX, p.y); }

Point Arm::Back(const Point& p, double pitch, double distance) const {
  const double a = Azimuth(p);
  const double h = distance * std::cos(pitch);
  return {p.x - h * std::cos(a), p.y - h * std::sin(a), p.z + distance * std::sin(pitch)};
}

std::optional<Joints> Arm::Solve(const Point& p, double pitch) const {
  const double r = Radius(p);
  const double wr = r - kHand * std::cos(pitch);
  const double wz = p.z - kShoulderZ + kHand * std::sin(pitch);
  const double c = (wr * wr + wz * wz - kUpper * kUpper - kFore * kFore) / (2.0 * kUpper * kFore);
  if (std::abs(c) > 1.0) return std::nullopt;

  const double bend = std::acos(c);
  const double upper = std::atan2(-wz, wr) - std::atan2(kFore * std::sin(bend), kUpper + kFore * std::cos(bend));
  Joints q;
  q[0] = Azimuth(p);
  q[1] = upper + std::numbers::pi / 2.0 - kOffset;
  q[2] = upper + bend - q[1];
  q[3] = pitch - upper - bend;
  for (int i = 0; i < 4; ++i) {
    if (q[i] < lower_[i] || q[i] > upper_[i]) return std::nullopt;
  }
  return q;
}

Tool Arm::Forward(const Joints& q) const {
  const double upper = q[1] + kOffset - std::numbers::pi / 2.0;
  const double fore = q[1] + q[2];
  const double pitch = fore + q[3];
  const double r = kUpper * std::cos(upper) + kFore * std::cos(fore) + kHand * std::cos(pitch);
  const double z = kShoulderZ - kUpper * std::sin(upper) - kFore * std::sin(fore) - kHand * std::sin(pitch);

  Tool t;
  t.position = {kBaseX + r * std::cos(q[0]), r * std::sin(q[0]), z};
  t.yaw = q[0];
  t.pitch = pitch;
  return t;
}

std::vector<Sphere> Arm::Spheres(const Joints& q, double finger) const {
  const double c0 = std::cos(q[0]);
  const double s0 = std::sin(q[0]);
  std::vector<Sphere> out;
  const auto add = [&](double r0, double z0, double theta, double x, double y, double z, double radius) {
    const double r = r0 + x * std::cos(theta) + z * std::sin(theta);
    out.push_back({{kBaseX + r * c0 - y * s0, r * s0 + y * c0, z0 - x * std::sin(theta) + z * std::cos(theta)},
                   radius});
  };
  const double t3 = q[1];
  const double t4 = q[1] + q[2];
  const double t5 = t4 + q[3];
  const double r3 = kUpperX * std::cos(t3) + kUpperZ * std::sin(t3);
  const double z3 = kShoulderZ - kUpperX * std::sin(t3) + kUpperZ * std::cos(t3);
  const double r4 = r3 + kFore * std::cos(t4);
  const double z4 = z3 - kFore * std::sin(t4);
  for (const auto& l : kLink3) add(0.0, kShoulderZ, t3, l.x, l.y, l.z, l.r);
  for (const auto& l : kLink4) add(r3, z3, t4, l.x, l.y, l.z, l.r);
  for (const auto& l : kLink5) add(r4, z4, t5, l.x, l.y, l.z, l.r);
  for (const auto& l : kFinger) {
    add(r4, z4, t5, kFingerX + l.x, kFingerY + finger + l.y, l.z, l.r);
    add(r4, z4, t5, kFingerX + l.x, -kFingerY - finger - l.y, l.z, l.r);
  }
  return out;
}

double Arm::PadHalfExtent(double pitch) {
  return kPadHalfLength * std::abs(std::sin(pitch)) + kPadHalfHeight * std::abs(std::cos(pitch));
}

}
