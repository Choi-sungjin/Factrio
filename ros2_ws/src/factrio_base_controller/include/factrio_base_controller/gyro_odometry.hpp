// ROS-free pieces of the base controller so they can be unit tested:
//   SpeedLimiter  velocity / acceleration / deceleration limits for one axis
//   GyroBias      gyro z bias: average over the first still window, then slow tracking while still
//   GyroOdometry  pose integration: translation from the wheels, rotation from the gyro (or the wheels
//                 until the bias is known / when there is no IMU)
// Gyro handling follows Project2_Turtle_Ninja swerve_controller (D12): bias = mean of the first
// `bias_time_s` still, then tracked only after `still_hold_s` of stillness and when |w - bias| < gate.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace factrio_base_controller
{

// Same parameters, sign rules and order (jerk -> acceleration -> velocity) as ros2_controllers
// diff_drive_controller's SpeedLimiter, so tuned values copy over unchanged. NaN = no limit.
//   max_acceleration >= 0 (speeding up forward/ccw)    max_deceleration <= 0 (slowing from forward/ccw)
//   max_acceleration_reverse <= 0 (speeding up reverse/cw)  max_deceleration_reverse >= 0 (slowing from reverse/cw)
//   max_jerk >= 0, min_jerk <= 0
struct SpeedLimiter
{
  double max_v{std::numeric_limits<double>::quiet_NaN()};
  double min_v{std::numeric_limits<double>::quiet_NaN()};
  double max_acc{std::numeric_limits<double>::quiet_NaN()};
  double max_dec{std::numeric_limits<double>::quiet_NaN()};
  double max_acc_rev{std::numeric_limits<double>::quiet_NaN()};
  double max_dec_rev{std::numeric_limits<double>::quiet_NaN()};
  double max_jerk{std::numeric_limits<double>::quiet_NaN()};
  double min_jerk{std::numeric_limits<double>::quiet_NaN()};

  static double clamp_nan(double v, double lo, double hi)
  {
    if (!std::isnan(lo)) {v = std::max(v, lo);}
    if (!std::isnan(hi)) {v = std::min(v, hi);}
    return v;
  }

  bool valid() const
  {
    auto ok = [](double x, bool nonneg) {return std::isnan(x) || (nonneg ? x >= 0.0 : x <= 0.0);};
    return ok(max_acc, true) && ok(max_dec, false) && ok(max_acc_rev, false) && ok(max_dec_rev, true) &&
           ok(max_jerk, true) && ok(min_jerk, false) &&
           (std::isnan(max_v) || std::isnan(min_v) || min_v <= max_v);
  }

  // v: target, v0: last output, v1: output before that, dt [s]
  double limit(double v, double v0, double v1, double dt) const
  {
    if (dt > 0.0) {
      // jerk
      const double dv_prev = v0 - v1;
      const double dv = clamp_nan(v - v0 - dv_prev, std::isnan(min_jerk) ? NAN : min_jerk * dt * dt,
        std::isnan(max_jerk) ? NAN : max_jerk * dt * dt);
      v = v0 + dv_prev + dv;
      // acceleration (forward/ccw when the last output is >= 0, reverse/cw otherwise)
      double lo, hi;
      if (v0 >= 0.0) {
        lo = std::isnan(max_dec) ? NAN : max_dec * dt;
        hi = std::isnan(max_acc) ? NAN : max_acc * dt;
      } else {
        lo = std::isnan(max_acc_rev) ? NAN : max_acc_rev * dt;
        hi = std::isnan(max_dec_rev) ? NAN : max_dec_rev * dt;
      }
      v = v0 + clamp_nan(v - v0, lo, hi);
    }
    return clamp_nan(v, min_v, max_v);
  }
};

class GyroBias
{
public:
  GyroBias(double bias_time_s, double still_hold_s, double track_gate, double track_tau_s)
  : bias_time_s_(bias_time_s), still_hold_s_(still_hold_s), gate_(track_gate), tau_s_(track_tau_s) {}

  // w: raw gyro z [rad/s]; still: robot commanded and measured still this cycle
  void update(double w, bool still, double dt)
  {
    still_for_ = still ? still_for_ + dt : 0.0;
    if (!ready_) {
      if (still) {
        sum_ += w * dt;
        time_ += dt;
        if (time_ >= bias_time_s_) {
          bias_ = sum_ / time_;
          ready_ = true;
        }
      }
      return;
    }
    if (still_for_ >= still_hold_s_ && std::abs(w - bias_) < gate_ && tau_s_ > 0.0) {
      bias_ += (w - bias_) * std::min(1.0, dt / tau_s_);
    }
  }

  bool ready() const {return ready_;}
  double bias() const {return bias_;}

private:
  double bias_time_s_, still_hold_s_, gate_, tau_s_;
  double sum_{0.0}, time_{0.0}, still_for_{0.0}, bias_{0.0};
  bool ready_{false};
};

class GyroOdometry
{
public:
  // ds: forward travel this cycle [m]; dyaw: rotation this cycle [rad]
  void integrate(double ds, double dyaw, double dt)
  {
    const double mid = yaw_ + 0.5 * dyaw;  // second-order (midpoint) integration
    x_ += ds * std::cos(mid);
    y_ += ds * std::sin(mid);
    yaw_ = std::atan2(std::sin(yaw_ + dyaw), std::cos(yaw_ + dyaw));
    if (dt > 0.0) {
      v_ = ds / dt;
      w_ = dyaw / dt;
    }
  }

  void reset() {x_ = y_ = yaw_ = v_ = w_ = 0.0;}
  double x() const {return x_;}
  double y() const {return y_;}
  double yaw() const {return yaw_;}
  double v() const {return v_;}
  double w() const {return w_;}

private:
  double x_{0.0}, y_{0.0}, yaw_{0.0}, v_{0.0}, w_{0.0};
};

}  // namespace factrio_base_controller
