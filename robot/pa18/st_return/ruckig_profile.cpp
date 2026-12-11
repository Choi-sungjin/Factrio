#include "geometry.hpp"
#include <ruckig/ruckig.hpp>
#include <algorithm>
#include <array>
#include <cmath>

// Read from the same checksum-verified trajectory as the native ST -> FR executor.
extern "C" bool forward_endpoint(const char* file, double* angles, double* xyz, double* tool) {
    try {
        const auto scene = pa18::load_plan(file);
        std::copy(scene.q.back().begin(), scene.q.back().end(), angles);
        std::copy(scene.goal.begin(), scene.goal.end(), xyz);
        *tool = scene.tool;
        return true;
    } catch (...) {
        return false;
    }
}

// A scalar Ruckig trajectory synchronizes all joints along a straight joint-space path.
// Up to eight rows: time, normalized position, velocity and acceleration. Each pair
// bounds a constant-jerk interval, reproduced by the controller's quintic interpolation.
extern "C" int forward_profile(double vmax, double amax, double jmax, double* rows) {
    try {
        if (!(std::isfinite(vmax) && std::isfinite(amax) && std::isfinite(jmax) &&
              vmax > 0 && amax > 0 && jmax > 0)) return 0;
        ruckig::InputParameter<1> input;
        input.current_position = {0};
        input.current_velocity = {0};
        input.current_acceleration = {0};
        input.target_position = {1};
        input.target_velocity = {0};
        input.target_acceleration = {0};
        input.max_velocity = {vmax};
        input.max_acceleration = {amax};
        input.max_jerk = {jmax};
        ruckig::Trajectory<1> trajectory;
        if (ruckig::Ruckig<1>().calculate(input, trajectory) < 0) return 0;
        const auto phases = trajectory.get_profiles()[0][0].t;
        double time = 0.;
        int count = 1;
        std::fill_n(rows, 4, 0.);
        for (double duration : phases) {
            if (duration <= 0.) continue;
            time += duration;
            std::array<double, 1> q, v, a;
            trajectory.at_time(time, q, v, a);
            rows[4*count] = time;
            rows[4*count+1] = q[0];
            rows[4*count+2] = v[0];
            rows[4*count+3] = a[0];
            ++count;
        }
        return count;
    } catch (...) {
        return 0;
    }
}
