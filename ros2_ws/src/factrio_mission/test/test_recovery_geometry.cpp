#include <cassert>
#include <cmath>
#include "factrio_mission/recovery_geometry.hpp"

int main()
{
  using namespace factrio_mission;
  // Regression run_1796981193: survey deferred, all three tags unseen. Each
  // destination must trigger an empty-handed lookup; carrying with no pose must
  // hold, never turn a skipped survey into an unreachable-bin floor release.
  for (int tid : {30, 31, 32}) {
    (void)tid;
    assert(bin_lookup_action(false, false) == BinLookupAction::SEARCH_EMPTY_HANDED);
    assert(bin_lookup_action(false, true) == BinLookupAction::HOLD_CARRIED);
    assert(bin_lookup_action(true, false) == BinLookupAction::USE_CACHED);
    assert(bin_lookup_action(true, true) == BinLookupAction::USE_CACHED);
    assert(bin_lookup_action(false, true, true) == BinLookupAction::SEARCH_CARRIED);
    assert(bin_lookup_action(false, false, true) == BinLookupAction::SEARCH_EMPTY_HANDED);
    assert(bin_lookup_action(true, true, true) == BinLookupAction::USE_CACHED);
  }
  // A 45.8 cm centre gap passed the former 28 cm separation rule, while the can
  // still obstructs the PET's axial approach. Both ends and rotated axes matter.
  assert(in_pick_access(0.458, 0.0, 0.0, 0.125));
  assert(in_pick_access(-0.458, 0.0, 0.0, 0.125));
  assert(in_pick_access(0.0, 0.458, std::acos(-1.0) / 2.0, 0.125));
  assert(!in_pick_access(0.458, 0.50, 0.0, 0.125));
  assert(!in_pick_access(1.0, 0.0, 0.0, 0.125));
  assert(in_pick_access(0.458, 0.0, std::nullopt, 0.125));
  // Carton at (255,42) mm from base, arm joint at -80 mm: small correction,
  // then re-observe/replan; never lower the 10 degree joint margin.
  const auto d = joint_margin_trim(0.335, 0.042);
  assert(d && *d > 0.040 && *d <= 0.050);
  assert(std::abs(std::hypot(0.335 - *d, 0.042) - 0.295) < 1e-9);
  assert(!joint_margin_trim(0.45, 0.042));
  assert(!joint_margin_trim(0.28, 0.042));
  assert(!joint_margin_trim(-0.335, 0.042));
  assert(!joint_margin_trim(0.335, 0.30));
  for (unsigned c : {102U, 202U, 9002U}) {assert(localization_error(c));}
  for (unsigned c : {0U, 208U, 9003U}) {assert(!localization_error(c));}
}
