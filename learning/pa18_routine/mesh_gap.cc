#include <fcl/geometry/bvh/BVH_model.h>
#include <fcl/math/bv/OBBRSS.h>
#include <fcl/narrowphase/distance.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
using Mesh = fcl::BVHModel<fcl::OBBRSSd>;
std::array<Mesh, 3> meshes;

fcl::Transform3d pose(double angle, double x, double z) {
    auto result = fcl::Transform3d::Identity();
    result.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()).toRotationMatrix();
    result.translation() = Eigen::Vector3d(x, 0, z);
    return result;
}

double distance(const Mesh& other, const fcl::Transform3d& wrist) {
    fcl::DistanceRequestd request;
    fcl::DistanceResultd result;
    return fcl::distance(&meshes[0], wrist, &other, fcl::Transform3d::Identity(), request, result);
}
}

extern "C" int add_mesh(int index, const double* vertices, int count) {
    if (index < 0 || index >= 3 || count <= 0) return 0;
    auto& mesh = meshes[index];
    if (mesh.beginModel(count, 3 * count) != 0) return 0;
    for (int i = 0; i < count; ++i, vertices += 9) {
        if (mesh.addTriangle(Eigen::Map<const Eigen::Vector3d>(vertices),
                             Eigen::Map<const Eigen::Vector3d>(vertices + 3),
                             Eigen::Map<const Eigen::Vector3d>(vertices + 6)) != 0) return 0;
    }
    return mesh.endModel() == 0;
}

extern "C" double minimum_self_gap(const double* q, int count) {
    double minimum = std::numeric_limits<double>::infinity();
    for (int i = 0; i < count; ++i, q += 4) {
        // Both links turn with base yaw, so express the wrist in their common yaw frame.
        const double a = q[1], b = a + q[2], pitch = b + q[3];
        const double x = .024 * std::cos(a) + .128 * std::sin(a) + .124 * std::cos(b);
        const double z = .0595 + .128 * std::cos(a) - .024 * std::sin(a) - .124 * std::sin(b);
        const auto wrist = pose(pitch, x, z);
        minimum = std::min(minimum, distance(meshes[1], wrist));
        minimum = std::min(minimum, distance(meshes[2], pose(a, 0, .0595).inverse() * wrist));
    }
    return minimum;
}
