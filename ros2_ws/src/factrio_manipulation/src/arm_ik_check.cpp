// Prints IK/FK results for a few points so the C++ port can be compared with the tutor's arm_ik.py.
#include <cstdio>

#include "factrio_manipulation/arm_ik.hpp"

int main()
{
  factrio_manipulation::ArmIk ik;
  const double pts[][4] = {{0.243, 0.0, 0.05, 0.8726646259971653}, {0.243, 0.0, 0.10, 0.8726646259971653},
    {0.25, 0.03, 0.08, 0.7853981633974488}, {0.20, -0.05, 0.12, 1.1344640137963147}};
  for (const auto & p : pts) {
    const auto q = ik.inverse({p[0], p[1], p[2]}, p[3]);
    if (!q) {std::printf("(%.3f %.3f %.3f) pitch %.2f -> none\n", p[0], p[1], p[2], p[3]); continue;}
    double pitch;
    const auto f = ik.forward(*q, &pitch);
    std::printf("(%.3f %.3f %.3f) pitch %.2f -> q [%.5f %.5f %.5f %.5f] fk (%.5f %.5f %.5f) %.5f\n",
      p[0], p[1], p[2], p[3], (*q)[0], (*q)[1], (*q)[2], (*q)[3], f[0], f[1], f[2], pitch);
  }
  return 0;
}
