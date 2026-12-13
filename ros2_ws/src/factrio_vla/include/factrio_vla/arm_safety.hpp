// PA18 팔(OpenMANIPULATOR-X) 관절 한계·자세 상수와 직선 관절 경로 간격 검사.
// 값과 검사 방식은 robot/pa18의 api_grasp.py(치수·한계·카메라 상자), jacobian_approach.py(safe_segment)와 같다.
// 좌표는 base_link 기준(m), 관절은 joint1..joint4(rad).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace factrio_vla
{

using Joints = std::array<double, 4>;

// 팔 치수(URDF).
constexpr double kShoulderX = -0.092 + 0.012;         // joint1 축 x
constexpr double kShoulderZ = 0.091 + 0.017 + 0.0595;  // joint2 높이
inline const double kL1 = std::hypot(0.024, 0.128);    // joint2→joint3
inline const double kL1Ang = std::atan2(0.128, 0.024); // 관절 0일 때 위팔 각도(수평 기준)
constexpr double kL2 = 0.124;                          // joint3→joint4
constexpr double kTool = 0.139;                        // joint4→도구점(st·dr 검사와 같은 값)

// ros2_control PA18 물리 한계.
constexpr std::array<std::array<double, 2>, 4> kLimits{{
  {-3.1415, 3.14}, {-2.0755, 1.8545}, {-2.0417, 1.5708}, {-1.8239, 2.1813}}};
constexpr double kGripLo = -0.010;  // 그리퍼 한계(m)
constexpr double kGripHi = 0.019;

// 앞쪽 뒤집힌 Pi 카메라 마운트 상자(base_link)와 추가 여유, 도구 끝 최소 높이.
constexpr std::array<double, 3> kCamLo{0.07, -0.065, -0.01};
constexpr std::array<double, 3> kCamHi{0.16, 0.075, 0.115};
constexpr double kCameraMargin = 0.012;
constexpr double kMinTipZ = 0.028;

// 이름 붙은 자세.
constexpr Joints kRest{-0.001534, -2.058602, 1.503301, 0.676486};  // st 접힌 자세(실측)
// lk(jog.yaml pose_look). MoveIt(moveit_core) 충돌 거리로 찾은 값(tools/lk_search, 2026-12-04):
// 이전 lk [0.0169, -0.9173, 0.5952, 0.9403]와 손목 카메라 시야가 비슷하고 몸체 간격 40.4 mm(이전 38.9 mm).
// st에서 곧장 가는 경로가 st 충돌 모델에 스치는 비율 24/80(이전 60/80).
constexpr Joints kLook{0.0, -0.7197, 0.6073, 0.8019};
constexpr Joints kLookPrevious{0.0169, -0.9173, 0.5952, 0.9403};
// st에서 빠져나올 때 거치는 자세. st 주변 ±0.005~0.03 rad 무작위 시작(225개, 80개×3) 모두
// st 충돌 모델(메시)에서 직선 경로가 충돌 없이 지나갔다. st에서 lk로 곧장 가면
// ±0.005 rad 시작 80개 중 60개가 출발 직후 몸체에 스친다(2026-12-04 PA18).
constexpr Joints kStExit{0.0, -1.6, 1.3, 0.4};
// SmolVLA 학습 데이터(240회) 첫 상태 평균.
constexpr Joints kVlaStart{0.0, 0.213, -0.266, 0.845};

inline double max_abs_diff(const Joints & a, const Joints & b)
{
  double m = 0.0;
  for (int i = 0; i < 4; ++i) {m = std::max(m, std::abs(a[i] - b[i]));}
  return m;
}

inline bool near_pose(const Joints & q, const Joints & pose, double tol)
{
  return max_abs_diff(q, pose) < tol;
}

// st 판정(standby_motion.at_rest와 같은 0.045 rad).
inline bool at_rest(const Joints & q) {return near_pose(q, kRest, 0.045);}

inline bool finite(const Joints & q)
{
  return std::all_of(q.begin(), q.end(), [](double v) {return std::isfinite(v);});
}

inline bool within_limits(const Joints & q, double margin = 0.0)
{
  for (int i = 0; i < 4; ++i) {
    if (q[i] < kLimits[i][0] + margin || q[i] > kLimits[i][1] - margin) {return false;}
  }
  return true;
}

inline Joints clamp_limits(Joints q, double margin)
{
  for (int i = 0; i < 4; ++i) {q[i] = std::clamp(q[i], kLimits[i][0] + margin, kLimits[i][1] - margin);}
  return q;
}

// 도구점 위치(base_link).
inline std::array<double, 3> tool_point(const Joints & q, double tool = kTool)
{
  const double t2 = kL1Ang - q[1], t3 = -(q[1] + q[2]), t4 = -(q[1] + q[2] + q[3]);
  const double r = kL1 * std::cos(t2) + kL2 * std::cos(t3) + tool * std::cos(t4);
  const double z = kL1 * std::sin(t2) + kL2 * std::sin(t3) + tool * std::sin(t4);
  return {kShoulderX + r * std::cos(q[0]), r * std::sin(q[0]), kShoulderZ + z};
}

// 한 자세: 도구 끝 높이와 링크 선분(위팔·아래팔·그리퍼)이 카메라 상자(여유 포함)를 지나는지.
inline bool pose_clear(const Joints & q, double tool, double margin)
{
  const std::array<double, 3> angles{kL1Ang - q[1], -(q[1] + q[2]), -(q[1] + q[2] + q[3])};
  const std::array<double, 3> lengths{kL1, kL2, tool + 0.020};
  std::array<std::array<double, 3>, 4> pts{};
  double r = 0.0, z = 0.0;
  const double c = std::cos(q[0]), s = std::sin(q[0]);
  pts[0] = {kShoulderX, 0.0, kShoulderZ};
  for (int k = 0; k < 3; ++k) {
    r += lengths[k] * std::cos(angles[k]);
    z += lengths[k] * std::sin(angles[k]);
    pts[k + 1] = {kShoulderX + r * c, r * s, kShoulderZ + z};
  }
  if (pts[3][2] - 0.020 * std::sin(angles[2]) < kMinTipZ) {return false;}
  for (int k = 0; k < 3; ++k) {
    double enter = -std::numeric_limits<double>::infinity();
    double leave = std::numeric_limits<double>::infinity();
    bool outside = false;
    for (int a = 0; a < 3; ++a) {
      const double o = pts[k][a], d = pts[k + 1][a] - pts[k][a];
      const double lo = kCamLo[a] - margin, hi = kCamHi[a] + margin;
      if (std::abs(d) < 1e-12) {
        if (o < lo || o > hi) {outside = true;}
        continue;
      }
      const double t1 = (lo - o) / d, t2 = (hi - o) / d;
      enter = std::max(enter, std::min(t1, t2));
      leave = std::min(leave, std::max(t1, t2));
    }
    if (!outside && std::max(0.0, enter) <= std::min(1.0, leave)) {return false;}
  }
  return true;
}

// 직선 관절 경로(first→last)를 0.008 rad 간격으로 검사한다. 관절 한계는 물리 한계.
inline bool safe_segment(
  const Joints & first, const Joints & last, double tool = kTool, double margin = kCameraMargin)
{
  if (!finite(first) || !finite(last) || !std::isfinite(tool) || tool <= 0 || margin < 0) {return false;}
  for (int i = 0; i < 4; ++i) {
    if (std::min(first[i], last[i]) < kLimits[i][0] || std::max(first[i], last[i]) > kLimits[i][1]) {
      return false;
    }
  }
  const int count = std::max(2, static_cast<int>(std::ceil(max_abs_diff(first, last) / 0.008)) + 1);
  for (int n = 0; n < count; ++n) {
    const double s = static_cast<double>(n) / (count - 1);
    Joints q;
    for (int i = 0; i < 4; ++i) {q[i] = first[i] + (last[i] - first[i]) * s;}
    const double r = .024*std::cos(q[1]) + .128*std::sin(q[1]) +
      .124*std::cos(q[1]+q[2]) + .159*std::cos(q[1]+q[2]+q[3]);
    if (kShoulderX+r*std::cos(q[0]) < -.10) {return false;}
    if (!pose_clear(q, tool, margin)) {return false;}
  }
  return true;
}

}  // namespace factrio_vla
