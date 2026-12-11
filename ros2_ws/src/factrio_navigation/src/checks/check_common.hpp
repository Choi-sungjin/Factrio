// 검사 실행 파일 공통: Probe 노드 만들기, 결과 파일 매개변수
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "factrio_navigation/nav_check.hpp"

namespace factrio_navigation::check
{
inline std::shared_ptr<Probe> make_probe(const std::string & name, int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto p = std::make_shared<Probe>(name);
  p->start();
  return p;
}
inline std::string out_path(Probe & p)
{
  return p.declare_parameter<std::string>("out", std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") +
           "/factrio_nav_checks.jsonl");
}
// 오도메트리/지도 기준 로봇 자세(x, y, yaw)
inline bool robot_pose(Probe & p, const std::string & frame, double & x, double & y, double & yaw)
{
  auto T = p.lookup(frame, "base_footprint", 0.5);
  if (!T) {return false;}
  x = T->getOrigin().x();
  y = T->getOrigin().y();
  double r, pi;
  tf2::Matrix3x3(T->getRotation()).getRPY(r, pi, yaw);
  return true;
}
inline const std::vector<double> kLook{0.0, -0.7197, 0.6073, 0.8019};
}  // namespace factrio_navigation::check
