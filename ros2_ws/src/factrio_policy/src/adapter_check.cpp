// Standalone unit test / verification CLI for ActionAdapter (no ROS master/daemon needed).
// Verifies acceptance of valid poses and rejection of out-of-range test inputs (e.g. 29mm gripper).

#include <iostream>
#include <string>
#include <vector>

#include "factrio_policy/action_adapter.hpp"

int main()
{
  factrio_policy::AdapterConfig cfg;
  cfg.raw_is_normalized = false;  // physical units [rad, rad, rad, rad, m]
  factrio_policy::ActionAdapter adapter(cfg);

  struct Case
  {
    std::string name;
    std::vector<double> raw;
    bool expect_accept;
  };

  const std::vector<Case> cases{
    {"valid_ready_pose", {0.0, -0.4, 0.3, 0.4, 0.015}, true},
    {"reject_gripper_29mm", {0.0, -0.4, 0.3, 0.4, 0.029}, false},
    {"reject_joint1_limit", {3.10, -0.4, 0.3, 0.4, 0.015}, false},
    {"reject_floor_collision", {0.0, 0.9, 0.5, 0.4, 0.015}, false},
    {"reject_dim_mismatch", {0.0, -0.4, 0.3}, false},
  };

  int failed = 0;
  for (const auto & c : cases) {
    const auto res = adapter.validate(c.raw);
    const bool ok = (res.accepted == c.expect_accept);
    if (!ok) {++failed;}
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << c.name
              << " -> accepted=" << (res.accepted ? "true" : "false");
    if (!res.accepted) {
      std::cout << " (reason: " << res.reject_reason << ")";
    } else {
      std::cout << " ee=(" << res.ee_pos_base_m[0] << ", "
                << res.ee_pos_base_m[1] << ", " << res.ee_pos_base_m[2] << ") m";
    }
    std::cout << "\n";
  }

  // Test 6-D Unified VLA with HOLD gate (e.g. ambiguous / absent object)
  factrio_policy::AdapterConfig cfg6;
  cfg6.expected_dim = 6;
  factrio_policy::ActionAdapter adapter6(cfg6);
  const auto hold_res = adapter6.validate({0.0, -0.4, 0.3, 0.4, 0.015, -1.0});
  const bool hold_ok = (!hold_res.accepted && hold_res.hold_requested);
  if (!hold_ok) {++failed;}
  std::cout << (hold_ok ? "[PASS] " : "[FAIL] ")
            << "vla_6d_hold_gate -> accepted=false, hold_requested="
            << (hold_res.hold_requested ? "true" : "false")
            << " (reason: " << hold_res.reject_reason << ")\n";

  // Test 8-D Mobile + Arm + Gate Unified VLA
  factrio_policy::AdapterConfig cfg8;
  cfg8.expected_dim = 8;
  factrio_policy::ActionAdapter adapter8(cfg8);
  const auto mob_res = adapter8.validate({0.08, -0.2, 0.0, -0.4, 0.3, 0.4, 0.015, 0.0});
  if (!mob_res.accepted) {++failed;}
  std::cout << (mob_res.accepted ? "[PASS] " : "[FAIL] ")
            << "vla_8d_mobile_arm_valid -> accepted="
            << (mob_res.accepted ? "true" : "false")
            << " unit=" << mob_res.unit << "\n";

  return failed == 0 ? 0 : 1;
}
