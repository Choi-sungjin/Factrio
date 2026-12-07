#pragma once

#include <array>
#include <optional>
#include <vector>

namespace astra {

using Joints = std::array<double, 4>;

struct Point {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Tool {
  Point position;
  double yaw = 0.0;
  double pitch = 0.0;
};

struct Sphere {
  Point center;
  double radius = 0.0;
};

class Arm {
 public:
  Arm(const Joints& lower, const Joints& upper);

  std::optional<Joints> Solve(const Point& p, double pitch) const;
  Tool Forward(const Joints& q) const;
  std::vector<Sphere> Spheres(const Joints& q, double finger) const;
  double Azimuth(const Point& p) const;
  double Radius(const Point& p) const;
  Point Back(const Point& p, double pitch, double distance) const;
  static double PadHalfExtent(double pitch);

 private:
  Joints lower_;
  Joints upper_;
};

}
