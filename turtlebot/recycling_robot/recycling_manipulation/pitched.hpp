#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <opencv2/core.hpp>

namespace recycling {
// Waffle MPX URDF. The shoulder is 80 mm behind the footprint origin.
// Positive pitch points the fingers down. Select the elbow-above-wrist branch.
inline std::array<double, 4> pitched_joints(double x, double y, double z, double pitch) {
  const double upper = std::hypot(.024, .128), fore = .124, hand = .126;
  const double horizontal = std::hypot(x + .080, y) - hand * std::cos(pitch);
  const double vertical = z - .1775 + hand * std::sin(pitch);
  const double cosine = (horizontal*horizontal + vertical*vertical - upper*upper - fore*fore)/(2*upper*fore);
  if (!std::isfinite(cosine) || std::abs(cosine) > 1)
    throw std::runtime_error("pitched wrist out of reach; reposition base or change pitch");
  const double elbow = -std::acos(cosine), alpha = std::atan2(.128, .024);
  const double q2 = alpha - std::atan2(vertical,horizontal) + std::atan2(fore*std::sin(elbow),upper+fore*cosine);
  const double q3 = -elbow-alpha, q4 = pitch-q2-q3, yaw = std::atan2(y,x+.080);
  if (std::abs(yaw)>2.82743 || q2 < -1.79070 || q2 > 1.57079 || q3 < -.94247 || q3 > 1.38230 ||
      q4 < -1.79070 || q4 > 2.04203)
    throw std::runtime_error("pitched pose outside joint limits; reposition base or change pitch");
  return {yaw,q2,q3,q4};
}

// Separating-axis distance bound between the D435 collision box and the
// oriented local bounding boxes of the two URDF meshes nearest the camera.
inline double camera_gap(const std::array<double,4>& q) {
  using V = cv::Vec3d;
  const auto rotation = [&](double pitch) {
    const double c=std::cos(q[0]), s=std::sin(q[0]), cp=std::cos(pitch), sp=std::sin(pitch);
    return cv::Matx33d(c*cp,-s,c*sp,s*cp,c,s*sp,-sp,0,cp);
  };
  auto gap = [](V origin, const cv::Matx33d &r, V low, V high) {
    const V camera(.1085297,0,.0875), camera_half(.012525,.045,.0125);
    const V delta=origin+r*((low+high)*.5)-camera, half=(high-low)*.5;
    double separation=-1;
    auto test = [&](V axis) {
      const double len=cv::norm(axis);
      if (len < 1e-7) return;
      axis *= 1./len;
      const V local=r.t()*axis;
      double distance=std::abs(delta.dot(axis));
      for(int i=0;i<3;++i) distance -= std::abs(axis[i])*camera_half[i]+std::abs(local[i])*half[i];
      separation=std::max(separation,distance);
    };
    for(int i=0;i<3;++i) {
      V axis(0,0,0); axis[i]=1;
      test(axis);
      test(r*axis);
      for(int j=0;j<3;++j) { V other(0,0,0); other[j]=1; test(axis.cross(r*other)); }
    }
    return separation;
  };
  const auto fore=rotation(q[1]+q[2]), wrist=rotation(q[1]+q[2]+q[3]);
  V elbow=V(-.08,0,.1775)+rotation(q[1])*V(.024,0,.128);
  V hand=elbow+fore*V(.124,0,0);
  return std::min(gap(elbow,fore,{-.0025,-.021,-.01425},{.13525,.0234,.01425}),
                  gap(hand,wrist,{-.0025,-.0643,-.029},{.0871,.0643,.03975}));
}
}
