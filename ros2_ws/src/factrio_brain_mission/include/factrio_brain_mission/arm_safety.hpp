// PA18 팔 직선 관절 경로 간격 검사(factrio_vla/arm_safety.hpp, robot/pa18 jacobian_approach.safe_segment와 같은 계산).
// 미션 노드는 팔 목표를 보내기 전에 지금 자세 → 목표 경로를 이것으로 본다. 통과 못 하면 보내지 않는다(dry_run에서도 검사).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace factrio_brain_mission::safety
{

using J = std::array<double, 4>;

constexpr double kShoulderX = -0.080, kShoulderZ = 0.1675, kL2 = 0.124;
inline const double kL1 = std::hypot(0.024, 0.128);
inline const double kL1Ang = std::atan2(0.128, 0.024);
constexpr std::array<std::array<double, 2>, 4> kLimits{{
  {-3.1415, 3.14}, {-2.0755, 1.8545}, {-2.0417, 1.5708}, {-1.8239, 2.1813}}};
// 12-08: URDF(project3_cameras pi_camera_link 충돌 상자) 실제 크기. 앞 D435 마운트는 지금 로봇에 없다(예전 상자 x 0.07~0.16, z -0.01~0.115)
constexpr std::array<double, 3> kCamLo{0.047, -0.014, 0.056};    // 앞쪽 뒤집힌 Pi 카메라 마운트(base_link)
constexpr std::array<double, 3> kCamHi{0.076, 0.014, 0.082};

constexpr J kRest{-0.001534, -2.058602, 1.503301, 0.676486};    // st 접힌 자세(실측)
constexpr J kStExit{0.0, -1.6, 1.3, 0.4};                        // st에서 빠져나올 때 거치는 자세(st 충돌 모델 0/225)
constexpr J kLook{0.0, -0.7197, 0.6073, 0.8019};                 // lk(MoveIt 간격 탐색값, jog.yaml pose_look)

struct Check
{
  double tool{0.139};       // joint4 → 도구점
  double ext{0.020};        // 도구점 너머 손가락 끝
  double min_tip_z{0.028};  // 손가락 끝 최소 높이(base_link)
  double cam_margin{0.012}; // 카메라 마운트 상자 여유
  bool cam_box{true};       // false면 카메라 마운트 상자 검사를 끈다(바닥·관절 한계만)
};

// 이동 구간(기본): st·dr 검사와 같은 기준
inline Check transit() {return {};}
// 바닥 물체를 쥐려고 내려가거나 쥔 뒤 들어 올리는 구간: IK 손끝(end_effector_link, 0.126 m) 1.5 cm 이상
inline Check grasp() {return {0.126, 0.0, 0.015, 0.012};}

inline double max_abs_diff(const J & a, const J & b)
{
  double m = 0;
  for (int i = 0; i < 4; ++i) {m = std::max(m, std::abs(a[i] - b[i]));}
  return m;
}

inline bool at_rest(const J & q) {return max_abs_diff(q, kRest) < 0.045;}

inline bool pose_clear(const J & q, const Check & c)
{
  const std::array<double, 3> ang{kL1Ang - q[1], -(q[1] + q[2]), -(q[1] + q[2] + q[3])};
  const std::array<double, 3> len{kL1, kL2, c.tool + c.ext};
  std::array<std::array<double, 3>, 4> p{};
  double r = 0, z = 0;
  const double co = std::cos(q[0]), si = std::sin(q[0]);
  p[0] = {kShoulderX, 0.0, kShoulderZ};
  for (int k = 0; k < 3; ++k) {
    r += len[k] * std::cos(ang[k]);
    z += len[k] * std::sin(ang[k]);
    p[k + 1] = {kShoulderX + r * co, r * si, kShoulderZ + z};
  }
  if (p[3][2] < c.min_tip_z) {return false;}
  // 12-08 실물: 던지기 와인드업에서 손끝이 차체 뒤(x -0.14)로 넘어가 전원 단자를 뜯었다.
  //   팔 끝 두 마디(손목·손끝)가 joint1 축보다 4 cm 넘게 뒤로 가면 막는다(차체 위 케이블·단자는 모델에 없다)
  for (int k = 2; k <= 3; ++k) {if (p[k][0] < kShoulderX - 0.04) {return false;}}
  if (!c.cam_box) {return true;}
  for (int k = 0; k < 3; ++k) {
    double enter = -std::numeric_limits<double>::infinity(), leave = std::numeric_limits<double>::infinity();
    bool outside = false;
    for (int a = 0; a < 3; ++a) {
      const double o = p[k][a], d = p[k + 1][a] - p[k][a];
      const double lo = kCamLo[a] - c.cam_margin, hi = kCamHi[a] + c.cam_margin;
      if (std::abs(d) < 1e-12) {if (o < lo || o > hi) {outside = true;} continue;}
      const double t1 = (lo - o) / d, t2 = (hi - o) / d;
      enter = std::max(enter, std::min(t1, t2));
      leave = std::min(leave, std::max(t1, t2));
    }
    if (!outside && std::max(0.0, enter) <= std::min(1.0, leave)) {return false;}
  }
  return true;
}

// 직선 관절 경로를 0.008 rad 간격으로 본다. 관절은 물리 한계 안이어야 한다.
inline bool safe_segment(const J & a, const J & b, const Check & c = {})
{
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {return false;}
    if (std::min(a[i], b[i]) < kLimits[i][0] || std::max(a[i], b[i]) > kLimits[i][1]) {return false;}
  }
  const int n = std::max(2, static_cast<int>(std::ceil(max_abs_diff(a, b) / 0.008)) + 1);
  for (int k = 0; k < n; ++k) {
    const double s = static_cast<double>(k) / (n - 1);
    J q;
    for (int i = 0; i < 4; ++i) {q[i] = a[i] + (b[i] - a[i]) * s;}
    if (!pose_clear(q, c)) {return false;}
  }
  return true;
}

}  // namespace factrio_brain_mission::safety
