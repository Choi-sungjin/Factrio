#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <openssl/sha.h>
#include <stdexcept>

namespace pa18 {
namespace {
constexpr double shoulder_x = -0.092 + 0.012;
constexpr double shoulder_z = 0.091 + 0.017 + 0.0595;
const double upper_length = std::hypot(0.024, 0.128);
const double upper_angle = std::atan2(0.128, 0.024);
constexpr double forearm_length = 0.124;
constexpr Q lower_limits{-3.1415, -2.0755, -2.0417, -1.8239};
constexpr Q upper_limits{3.14, 1.8545, 1.5708, 2.1813};
constexpr Q rest_pose{-0.001534, -2.058602, 1.503301, 0.676486};
constexpr size_t file_size = 69220;
constexpr std::array<std::array<unsigned char,SHA256_DIGEST_LENGTH>,6> profiles{{
    {0x21,0x57,0x0a,0x8e,0xd0,0x7e,0xe7,0xc6,0x0b,0xfe,0x45,0xcf,0xae,0x86,0xc4,0x74,0x4f,0xd4,0x69,0x96,0x1c,0x12,0x27,0x80,0xcd,0xd0,0x52,0x09,0x27,0x13,0xc9,0x3b},
    {0x97,0x3b,0x9c,0x66,0x0d,0x30,0xa9,0x18,0x67,0xbb,0xc8,0x16,0x6c,0x88,0x4f,0xc1,0x11,0x71,0x4b,0xf0,0xb6,0x2d,0x61,0x03,0x1b,0x1e,0xe9,0x53,0xe8,0xad,0x0e,0x54},
    {0x32,0x07,0x41,0x8a,0x6c,0xc0,0x6a,0xe1,0xb3,0xb7,0x18,0xe9,0xf3,0x55,0x08,0xa7,0x36,0x01,0x69,0x51,0xe2,0x0c,0x04,0xfb,0xd9,0xe4,0xfb,0xd5,0x45,0x0f,0x56,0xe5},
    {0x84,0x2a,0xbc,0x20,0x58,0x5f,0x6e,0xd4,0x85,0xb6,0x10,0x7d,0x19,0x60,0xbe,0x26,0xb5,0xb0,0xb7,0xa5,0xbe,0x3d,0xaf,0x83,0x8e,0xf8,0xd9,0x14,0xc9,0x44,0x9b,0x3a},
    {0x75,0x35,0x8a,0xdf,0x07,0x5b,0x45,0x07,0xf2,0x6b,0xa1,0xd9,0x57,0x4a,0x16,0x98,0x27,0x5a,0x52,0x74,0x78,0x9b,0x14,0x57,0x7a,0xb0,0xe8,0xd7,0xdb,0xd0,0xb1,0xab},
    {0x40,0xdb,0xe1,0x57,0xdd,0x5e,0xf5,0xc0,0x49,0xbb,0xe5,0xb9,0xd3,0xf5,0x49,0xef,0x9a,0x7a,0xd4,0x00,0xea,0x37,0xfd,0x05,0xb5,0x29,0x8a,0xed,0x4c,0xdc,0x0c,0x68},
}};

class Reader {
public:
    explicit Reader(const std::string& path) : bytes(file_size) {
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        const uint16_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
            throw std::runtime_error("plan format requires little-endian host");
        std::ifstream input(path, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())
                || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("missing or wrong length native plan");
        unsigned char digest[SHA256_DIGEST_LENGTH];
        if (!SHA256(bytes.data(), bytes.size(), digest)
                || std::none_of(profiles.begin(), profiles.end(), [&](const auto& p){ return std::equal(p.begin(),p.end(),digest); }))
            throw std::runtime_error("native plan checksum mismatch");
    }

    void read(double& value) { scalar(value); }
    void read(uint32_t& value) { scalar(value); }
    template<class Container> void read(Container& container) {
        for (auto& value : container) read(value);
    }
    void finish() const {
        if (pos != bytes.size()) throw std::logic_error("incomplete native plan decoding");
    }

private:
    std::vector<unsigned char> bytes;
    size_t pos = 8; // versioned signature included in the digest
    template<class T> void scalar(T& value) {
        if (sizeof(T) > bytes.size() - pos) throw std::runtime_error("truncated plan field");
        std::memcpy(&value, bytes.data()+pos, sizeof(T));
        pos += sizeof(T);
    }
};

bool hits_camera(const XYZ& origin, const XYZ& end) {
    constexpr double margin = 0.012;
    constexpr XYZ lo{0.07-margin, -0.065-margin, -0.01-margin};
    constexpr XYZ hi{0.16+margin, 0.075+margin, 0.115+margin};
    double enter = 0., leave = 1.;
    for (size_t i = 0; i < origin.size(); ++i) {
        const double delta = end[i] - origin[i];
        if (std::abs(delta) < 1e-12) {
            if (origin[i] < lo[i] || origin[i] > hi[i]) return false;
            continue;
        }
        const double a = (lo[i]-origin[i])/delta, b = (hi[i]-origin[i])/delta;
        enter = std::max(enter, std::min(a,b));
        leave = std::min(leave, std::max(a,b));
    }
    return enter <= leave;
}
}  // namespace

Plan load_plan(const std::string& path) {
    Reader data(path);
    Plan plan;
    plan.t.resize(285);
    plan.q.resize(285);
    plan.xyz.resize(350);
    plan.vertices.resize(1900);
    data.read(plan.t);
    data.read(plan.q);
    data.read(plan.xyz);
    data.read(plan.goal);
    data.read(plan.tool);
    data.read(plan.live_margins);
    data.read(plan.vertices);
    data.read(plan.starts);
    data.read(plan.axes);
    data.read(plan.supports);
    data.finish();
    return plan;
}

XYZ fk(const Q& q, double tool) {
    const double upper = upper_angle-q[1], forearm = -(q[1]+q[2]), wrist = forearm-q[3];
    const double r = upper_length*std::cos(upper) + forearm_length*std::cos(forearm) + tool*std::cos(wrist);
    const double z = upper_length*std::sin(upper) + forearm_length*std::sin(forearm) + tool*std::sin(wrist);
    return {shoulder_x + r*std::cos(q[0]), r*std::sin(q[0]), shoulder_z+z};
}

bool at_rest(const Q& q) {
    for (size_t i = 0; i < q.size(); ++i)
        if (!(std::abs(q[i] - rest_pose[i]) < 0.045)) return false;
    return true;
}

bool safe_pose(const Q& q, double tool) {
    if (!std::isfinite(tool) || tool <= 0) return false;
    for (size_t i = 0; i < q.size(); ++i)
        if (!(q[i] >= lower_limits[i] && q[i] <= upper_limits[i])) return false;

    const XYZ angles{upper_angle-q[1], -(q[1]+q[2]), -(q[1]+q[2]+q[3])};
    const XYZ lengths{upper_length, forearm_length, tool+0.020};
    const double cy = std::cos(q[0]), sy = std::sin(q[0]);
    XYZ prev{shoulder_x, 0., shoulder_z};
    double r = 0., z = 0.;
    for (size_t i = 0; i < lengths.size(); ++i) {
        r += lengths[i]*std::cos(angles[i]);
        z += lengths[i]*std::sin(angles[i]);
        const XYZ end{shoulder_x+r*cy, r*sy, shoulder_z+z};
        if (hits_camera(prev, end)) return false;
        prev = end;
    }
    return prev[2] - 0.020*std::sin(angles[2]) >= 0.028;
}

Q Plan::clearance(const Q& q) const {
    if (vertices.empty()) throw std::logic_error("native geometry missing");
    for (double joint : q)
        if (!std::isfinite(joint)) throw std::invalid_argument("invalid joints");
    const double pitch = -(q[1]+q[2]+q[3]);
    const double cy = std::cos(q[0]), sy = std::sin(q[0]);
    const double c = std::cos(pitch), s = std::sin(pitch);
    const XYZ wrist = fk(q, 0);
    Projection dx, dy, dz, offset;
    for (size_t a = 0; a < axes_count; ++a) {
        const XYZ& axis = axes[a];
        dx[a] = cy*c*axis[0] + sy*c*axis[1] + s*axis[2];
        dy[a] = -sy*axis[0] + cy*axis[1];
        dz[a] = -cy*s*axis[0] - sy*s*axis[1] + c*axis[2];
        offset[a] = wrist[0]*axis[0] + wrist[1]*axis[1] + wrist[2]*axis[2];
    }
    constexpr double infinity = std::numeric_limits<double>::infinity();
    Q gaps{infinity, infinity, infinity, infinity};
    for (size_t part = 0; part < starts.size(); ++part) {
        Projection low, high;
        low.fill(infinity);
        high.fill(-infinity);
        const size_t end = part+1 < starts.size() ? starts[part+1] : vertices.size();
        for (size_t v = starts[part]; v < end; ++v) {
            const XYZ& p = vertices[v];
            for (size_t a = 0; a < axes_count; ++a) {
                const double projected = p[0]*dx[a] + p[1]*dy[a] + p[2]*dz[a] + offset[a];
                low[a] = std::min(low[a], projected);
                high[a] = std::max(high[a], projected);
            }
        }
        for (size_t k = 0; k < gaps.size(); ++k) {
            double largest = -infinity;
            for (size_t a = 0; a < axes_count; ++a)
                largest = std::max(largest, std::max(low[a]-supports[k][1][a], supports[k][0][a]-high[a]));
            gaps[k] = std::min(gaps[k], largest);
        }
    }
    return gaps;
}
}  // namespace pa18
