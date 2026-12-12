#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace factrio_mission
{
enum class BinLookupAction {USE_CACHED, SEARCH_EMPTY_HANDED, SEARCH_CARRIED, HOLD_CARRIED};

// Survey completion/deferment is deliberately not an input: neither proves that
// the destination is known. carry_lookup: the pre-pick lookup only read from the look
// poses (no slot stops), so a still-unread bin is read with the front Pi camera at the
// slot stops while carrying; never a floor release for a missing pose.
inline BinLookupAction bin_lookup_action(bool have_usable_pose, bool carrying, bool carry_lookup = false)
{
  if (have_usable_pose) {return BinLookupAction::USE_CACHED;}
  if (!carrying) {return BinLookupAction::SEARCH_EMPTY_HANDED;}
  return carry_lookup ? BinLookupAction::SEARCH_CARRIED : BinLookupAction::HOLD_CARRIED;
}

// Nav2 controller, planner, and navigator expose different TF failure codes.
inline bool localization_error(unsigned code)
{
  return code == 102 || code == 202 || code == 9002;
}

// Reserve both end-on pickup corridors (22..65 cm from the target, 23 cm half-width).
// Unknown orientation reserves a disc. Used only to avoid obstructing future work;
// actual motion still requires fresh scans, swept footprint checks and Nav2.
inline bool in_pick_access(double dx, double dy, std::optional<double> axis, double radius)
{
  if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(radius)) {return true;}
  radius = std::max(0.045, radius);
  if (!axis || !std::isfinite(*axis)) {return std::hypot(dx, dy) < 0.65 + radius;}
  const double along = std::abs(std::cos(*axis) * dx + std::sin(*axis) * dy);
  const double across = std::abs(-std::sin(*axis) * dx + std::cos(*axis) * dy);
  const double ex = std::max({0.22 - along, 0.0, along - 0.65});
  const double ey = std::max(0.0, across - 0.23);
  return std::hypot(ex, ey) <= radius;
}

// One small forward correction of a near-limit nose-on grasp. Never invent a
// move for targets behind the arm, far outside reach, or requiring >5 cm travel.
inline std::optional<double> joint_margin_trim(double forward, double lateral)
{
  if (!std::isfinite(forward) || !std::isfinite(lateral) || forward <= 0.0 ||
    std::abs(lateral) >= 0.295) {return std::nullopt;}
  const double move = forward - std::sqrt(0.295 * 0.295 - lateral * lateral);
  if (move < 0.015 || move > 0.050) {return std::nullopt;}
  return move;
}
}  // namespace factrio_mission
