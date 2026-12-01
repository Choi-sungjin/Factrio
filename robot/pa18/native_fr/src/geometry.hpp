#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pa18 {
using Q = std::array<double, 4>;
using XYZ = std::array<double, 3>;

struct Plan {
    std::vector<double> t;
    std::vector<Q> q;
    std::vector<XYZ> xyz;
    XYZ goal;
    double tool;
    Q live_margins;
    Q clearance(const Q& reading) const;

private:
    static constexpr size_t axes_count = 41;
    using Projection = std::array<double, axes_count>;
    std::vector<XYZ> vertices;
    std::array<uint32_t, 35> starts;
    std::array<XYZ, axes_count> axes;
    // Each enrolled obstacle, including the single tube, has one interval per axis.
    std::array<std::array<Projection, 2>, 4> supports;
    friend Plan load_plan(const std::string&);
};

Plan load_plan(const std::string& file);
XYZ fk(const Q& q, double tool);
bool at_rest(const Q& q);
bool safe_pose(const Q& q, double tool);
}  // namespace pa18
