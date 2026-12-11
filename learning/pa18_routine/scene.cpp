#include "geometry.hpp"
#include <algorithm>
#include <memory>

static std::unique_ptr<pa18::Plan> scene;

extern "C" int load_scene(const char* path) {
    try {
        scene = std::make_unique<pa18::Plan>(pa18::load_plan(path));
        return 0;
    } catch (...) { return -1; }
}

extern "C" void probe(const double* positions, int count, double* result) {
    for (int i=0; i<count; ++i) {
        pa18::Q q{};
        std::copy_n(positions + 4*i, 4, q.begin());
        double* row=result + 8*i;
        row[0]=pa18::safe_pose(q,scene->tool);
        auto gaps=scene->clearance(q);
        auto tip=pa18::fk(q,scene->tool);
        std::copy(gaps.begin(),gaps.end(),row+1);
        std::copy(tip.begin(),tip.end(),row+5);
    }
}
