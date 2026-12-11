// ST-specific mesh clearance in the common yaw frame of the base and arm.
// The gripper model covers jaw travel on both sides, so no gripper command is needed.
#include "geometry.hpp"
#include <fcl/geometry/bvh/BVH_model.h>
#include <fcl/math/bv/OBBRSS.h>
#include <fcl/narrowphase/detail/primitive_shape_algorithm/triangle_distance.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>

namespace {
using Mesh = fcl::BVHModel<fcl::OBBRSSd>;
std::array<Mesh,3> meshes;
std::optional<pa18::Plan> scene;
fcl::Transform3d pose(double angle, double x, double z) {
    auto m = fcl::Transform3d::Identity();
    m.linear()=Eigen::AngleAxisd(angle,Eigen::Vector3d::UnitY()).toRotationMatrix();
    m.translation()=Eigen::Vector3d(x,0,z);
    return m;
}
constexpr double clearance = .00015;
// Query a clearance threshold directly: distant triangles need no exact closest point.
bool separated(const Mesh& fixed, const Mesh& moving, const fcl::Transform3d& tf,
               double gap, int i=0, int j=0) {
    const auto& a=fixed.getBV(i);
    const auto& b=moving.getBV(j);
    auto box=a.bv.obb;
    box.extent.array() += gap;
    if (!fcl::overlap(tf.linear(), tf.translation(), box, b.bv.obb)) return true;
    if (a.isLeaf() && b.isLeaf()) {
        const auto& ia=fixed.tri_indices[a.primitiveId()];
        const auto& ib=moving.tri_indices[b.primitiveId()];
        const auto *va=fixed.vertices, *vb=moving.vertices;
        Eigen::Vector3d p,q;
        return fcl::detail::TriangleDistanced::triDistance(
            va[ia[0]],va[ia[1]],va[ia[2]],vb[ib[0]],vb[ib[1]],vb[ib[2]],tf,p,q)>gap;
    }
    if (b.isLeaf() || (!a.isLeaf() && a.bv.size()>b.bv.size()))
        return separated(fixed,moving,tf,gap,a.leftChild(),j) &&
               separated(fixed,moving,tf,gap,a.rightChild(),j);
    return separated(fixed,moving,tf,gap,i,b.leftChild()) &&
           separated(fixed,moving,tf,gap,i,b.rightChild());
}
}

extern "C" int start_scene(const char* path) {
    try { scene=pa18::load_plan(path); return 1; }
    catch (...) { return 0; }
}
extern "C" int add_mesh(int index,const double* v,int n) {
    if (index<0 || index>=3 || n<=0) return 0;
    auto& m=meshes[index];
    if (m.beginModel(n,3*n)!=0) return 0;
    for (int i=0;i<n;++i,v+=9)
        if (m.addTriangle(Eigen::Map<const Eigen::Vector3d>(v),Eigen::Map<const Eigen::Vector3d>(v+3),
                          Eigen::Map<const Eigen::Vector3d>(v+6))!=0) return 0;
    return m.endModel()==0;
}
namespace {
bool group_clear(const double* values, int count) {
    pa18::Q q;
    std::copy_n(values+4*(count/2),4,q.begin());
    pa18::Q delta{};
    for (int i=0;i<count;++i)
        for (int j=0;j<4;++j)
            delta[j]=std::max(delta[j],std::abs(q[j]-values[4*i+j]));
    // Joint displacement times an upper bound on downstream radius bounds the
    // movement of every vertex. Base yaw cancels for the two self-distance tests.
    double relative=.55*delta[1]+.36*delta[2]+.22*delta[3];
    double world=relative+.55*delta[0];
    const auto gaps=scene->clearance(q);
    bool clear=true;
    for (size_t j=0;j<gaps.size();++j)
        clear=clear && gaps[j]>=scene->live_margins[j]+world;
    if (clear) {
        const double a=q[1], b=a+q[2], pitch=b+q[3];
        const double x=.024*std::cos(a)+.128*std::sin(a)+.124*std::cos(b);
        const double z=.0595+.128*std::cos(a)-.024*std::sin(a)-.124*std::sin(b);
        auto wrist=pose(pitch,x,z);
        clear=separated(meshes[1], meshes[0], wrist, clearance+relative) &&
              separated(meshes[2], meshes[0], pose(a,0,.0595).inverse()*wrist, clearance+relative);
    }
    if (clear || count==1) return clear;
    int half=count/2;
    return group_clear(values,half) && group_clear(values+4*half,count-half);
}
}
extern "C" int safe_samples(const double* values,int count) {
    if (!scene || count<1) return 0;
    for (int i=0;i<count;++i) {
        pa18::Q q; std::copy_n(values+4*i,4,q.begin());
        if (!pa18::safe_pose(q,scene->tool)) return 0;
    }
    return group_clear(values,count);
}
