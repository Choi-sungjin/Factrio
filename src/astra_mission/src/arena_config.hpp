#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "nlohmann/json.hpp"

namespace astra {

inline constexpr double kFootprintCenterX = -0.040;
inline constexpr double kFootprintHalfX = 0.165;
inline constexpr double kFootprintHalfY = 0.160;
inline constexpr double kBinDepthX = 0.196;
inline constexpr double kBinWidthY = 0.246;
inline constexpr double kOfficialStartX = -1.442;
inline constexpr double kOfficialStartY = -1.822;
inline constexpr double kOfficialStartYaw = 0.0;

struct Pose2D {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
};

struct Box2D {
  double cx = 0.0;
  double cy = 0.0;
  double hx = 0.0;
  double hy = 0.0;
  double yaw = 0.0;
};

struct BinSpec {
  std::string name;
  std::string bin_type;
  int32_t tag_id = 0;
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
};

struct SearchZone {
  std::string slot_id;
  std::string name;
  double cx = 0.0;
  double cy = 0.0;
  double sx = 0.0;
  double sy = 0.0;
};

struct ArenaConfig {
  std::string set_name;
  Pose2D start_pose;
  double min_x = -1.862;
  double min_y = -2.202;
  double max_x = 0.0;
  double max_y = 0.0;
  std::vector<Box2D> static_obstacles;
  std::vector<Box2D> bin_obstacles;
  std::vector<BinSpec> bins;
  std::vector<SearchZone> zones;
};

inline double NormalizeAngle(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

inline std::string CanonicalKind(const std::string& raw) {
  std::string lower;
  lower.reserve(raw.size());
  for (unsigned char c : raw) {
    if (!std::isspace(c)) {
      lower.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  if (lower.find("can") != std::string::npos) {
    return "can";
  }
  if (lower.find("pet") != std::string::npos || lower.find("bottle") != std::string::npos) {
    return "pet";
  }
  if (lower.find("paper") != std::string::npos || lower.find("carton") != std::string::npos ||
      lower.find("pack") != std::string::npos) {
    return "paper";
  }
  return lower;
}

inline Box2D RobotFootprintBox(const Pose2D& pose) {
  return {pose.x + kFootprintCenterX * std::cos(pose.yaw),
          pose.y + kFootprintCenterX * std::sin(pose.yaw),
          kFootprintHalfX,
          kFootprintHalfY,
          pose.yaw};
}

inline bool ObbOverlap(const Box2D& a, const Box2D& b, double margin) {
  const double dx = b.cx - a.cx;
  const double dy = b.cy - a.cy;
  const double ax_x = std::cos(a.yaw);
  const double ax_y = std::sin(a.yaw);
  const double ay_x = -ax_y;
  const double ay_y = ax_x;
  const double bx_x = std::cos(b.yaw);
  const double bx_y = std::sin(b.yaw);
  const double by_x = -bx_y;
  const double by_y = bx_x;
  const double bhx = b.hx + margin;
  const double bhy = b.hy + margin;

  const std::array<std::pair<double, double>, 4> axes = {{{ax_x, ax_y}, {ay_x, ay_y}, {bx_x, bx_y}, {by_x, by_y}}};
  for (const auto& [lx, ly] : axes) {
    const double proj_d = std::abs(dx * lx + dy * ly);
    const double proj_a = a.hx * std::abs(ax_x * lx + ax_y * ly) + a.hy * std::abs(ay_x * lx + ay_y * ly);
    const double proj_b = bhx * std::abs(bx_x * lx + bx_y * ly) + bhy * std::abs(by_x * lx + by_y * ly);
    if (proj_d > proj_a + proj_b) {
      return false;
    }
  }
  return true;
}

inline bool IsFootprintClear(const ArenaConfig& cfg, const Pose2D& pose, double wall_margin, double bin_margin) {
  const Box2D robot = RobotFootprintBox(pose);
  const double c = std::cos(robot.yaw);
  const double s = std::sin(robot.yaw);
  const double ex = robot.hx * std::abs(c) + robot.hy * std::abs(s);
  const double ey = robot.hx * std::abs(s) + robot.hy * std::abs(c);
  if (robot.cx - ex < cfg.min_x + 0.015 || robot.cx + ex > cfg.max_x - 0.015 ||
      robot.cy - ey < cfg.min_y + 0.015 || robot.cy + ey > cfg.max_y - 0.015) {
    return false;
  }
  for (const auto& obs : cfg.static_obstacles) {
    if (ObbOverlap(robot, obs, wall_margin)) {
      return false;
    }
  }
  for (const auto& bin : cfg.bin_obstacles) {
    if (ObbOverlap(robot, bin, bin_margin)) {
      return false;
    }
  }
  return true;
}

inline std::optional<std::filesystem::path> FindConfigFile(const std::string& explicit_path,
                                                           const std::string& filename) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!explicit_path.empty()) {
    fs::path p(explicit_path);
    if (fs::exists(p, ec)) {
      return p;
    }
    return std::nullopt;
  }

  std::vector<fs::path> candidates;
  try {
    const fs::path share_dir(ament_index_cpp::get_package_share_directory("astra_bringup"));
    candidates.push_back(share_dir / "config" / filename);
    candidates.push_back(share_dir / "maps" / filename);
    candidates.push_back(share_dir.parent_path().parent_path().parent_path().parent_path() / "sim" / "config" /
                         filename);
  } catch (...) {
  }
  candidates.push_back(fs::current_path() / "sim" / "config" / filename);
  candidates.push_back(fs::path("/astra/sim/config") / filename);

  for (const auto& p : candidates) {
    if (fs::exists(p, ec)) {
      return p;
    }
  }
  return std::nullopt;
}

inline bool LoadArenaConfig(const std::string& props_param, const std::string& layout_param,
                            const std::string& set_name, ArenaConfig& out, std::string& err) {
  const auto props_path = FindConfigFile(props_param, "mission_props.json");
  if (!props_path) {
    err = "cannot locate mission_props.json";
    return false;
  }
  const auto layout_path = FindConfigFile(layout_param, "project3_arena_quad_layout.json");
  if (!layout_path) {
    err = "cannot locate project3_arena_quad_layout.json";
    return false;
  }

  nlohmann::json props;
  nlohmann::json layout;
  try {
    std::ifstream pf(*props_path);
    pf >> props;
    std::ifstream lf(*layout_path);
    lf >> layout;
  } catch (const std::exception& e) {
    err = std::string("failed to parse config JSON: ") + e.what();
    return false;
  }

  if (!layout.contains("sets") || !layout["sets"].contains(set_name)) {
    err = "layout JSON missing set '" + set_name + "'";
    return false;
  }

  const auto& set_obj = layout["sets"][set_name];
  out = ArenaConfig{};
  out.set_name = set_name;

  const auto& origin = set_obj.at("origin_sim_m");
  const double ox = origin.at(0).get<double>();
  const double oy = origin.at(1).get<double>();

  if (set_obj.contains("bounds_sim_m")) {
    const auto& b = set_obj["bounds_sim_m"];
    out.min_x = b.at(0).get<double>();
    out.min_y = b.at(1).get<double>();
    out.max_x = b.at(2).get<double>();
    out.max_y = b.at(3).get<double>();
  }

  out.start_pose = {kOfficialStartX, kOfficialStartY, kOfficialStartYaw};
  if (set_obj.contains("spawn_poses_sim_m_deg") && set_obj["spawn_poses_sim_m_deg"].contains("start")) {
    const auto& s = set_obj["spawn_poses_sim_m_deg"]["start"];
    out.start_pose = {s.at(0).get<double>(), s.at(1).get<double>(),
                      s.at(2).get<double>() * std::numbers::pi / 180.0};
  }

  const double pad = 0.15;
  if (layout.contains("collision_boxes")) {
    for (const auto& box : layout["collision_boxes"]) {
      const double cx = box.at("center").at(0).get<double>();
      const double cy = box.at("center").at(1).get<double>();
      const double hx = box.at("size").at(0).get<double>() / 2.0;
      const double hy = box.at("size").at(1).get<double>() / 2.0;
      if (cx + hx >= out.min_x - pad && cx - hx <= out.max_x + pad &&
          cy + hy >= out.min_y - pad && cy - hy <= out.max_y + pad) {
        out.static_obstacles.push_back({cx, cy, hx, hy, 0.0});
      }
    }
  }
  if (layout.contains("mounts")) {
    for (const auto& m : layout["mounts"]) {
      const double cx = m.at("xy").at(0).get<double>();
      const double cy = m.at("xy").at(1).get<double>();
      const double r = m.at("r").get<double>();
      if (cx + r >= out.min_x - pad && cx - r <= out.max_x + pad &&
          cy + r >= out.min_y - pad && cy - r <= out.max_y + pad) {
        out.static_obstacles.push_back({cx, cy, r, r, 0.0});
      }
    }
  }

  if (!props.contains("bins") || !props.contains("floor_drop_zones_mm")) {
    err = "mission_props.json missing bins or floor_drop_zones_mm";
    return false;
  }

  for (const auto& b : props["bins"]) {
    BinSpec spec;
    spec.name = b.at("name").get<std::string>();
    spec.bin_type = CanonicalKind(b.at("bin_type").get<std::string>());
    spec.tag_id = b.at("tag_id").get<int32_t>();
    spec.x = ox + b.at("xy_mm").at(0).get<double>() / 1000.0;
    spec.y = oy + b.at("xy_mm").at(1).get<double>() / 1000.0;
    spec.yaw = b.at("yaw_deg").get<double>() * std::numbers::pi / 180.0;
    out.bins.push_back(spec);
    out.bin_obstacles.push_back({spec.x, spec.y, kBinDepthX / 2.0, kBinWidthY / 2.0, spec.yaw});
  }

  const auto& zones = props["floor_drop_zones_mm"];
  for (size_t i = 0; i < zones.size(); ++i) {
    const auto& z = zones[i];
    const double x0 = z.at("x_range").at(0).get<double>();
    const double x1 = z.at("x_range").at(1).get<double>();
    const double y0 = z.at("y_range").at(0).get<double>();
    const double y1 = z.at("y_range").at(1).get<double>();
    SearchZone sz;
    sz.slot_id = set_name + "/Item" + std::to_string(i + 1);
    sz.name = z.at("name").get<std::string>();
    sz.cx = ox + (x0 + x1) / 2000.0;
    sz.cy = oy + (y0 + y1) / 2000.0;
    sz.sx = (x1 - x0) / 1000.0;
    sz.sy = (y1 - y0) / 1000.0;
    out.zones.push_back(sz);
  }

  if (out.zones.size() != 3 || out.bins.empty()) {
    err = "unexpected zone or bin count in mission_props.json";
    return false;
  }
  return true;
}

inline std::vector<Pose2D> BuildSearchScanCandidates(const ArenaConfig& cfg, size_t zone_index) {
  const auto& zone = cfg.zones.at(zone_index);
  const std::array<double, 3> base_headings = {0.0, -std::numbers::pi / 2.0, 118.0 * std::numbers::pi / 180.0};
  std::array<double, 3> ordered{};
  if (zone_index == 0) {
    ordered = {base_headings[0], base_headings[1], base_headings[2]};
  } else if (zone_index == 1) {
    ordered = {base_headings[1], base_headings[0], base_headings[2]};
  } else {
    ordered = {base_headings[2], base_headings[0], base_headings[1]};
  }

  std::vector<Pose2D> out;
  const auto try_add = [&](double heading, double dist, double lateral) {
    const double x = zone.cx - dist * std::cos(heading) - lateral * std::sin(heading);
    const double y = zone.cy - dist * std::sin(heading) + lateral * std::cos(heading);
    const double yaw = std::abs(lateral) < 1e-6 ? heading : std::atan2(zone.cy - y, zone.cx - x);
    const Pose2D cand{x, y, NormalizeAngle(yaw)};
    if (std::hypot(x - zone.cx, y - zone.cy) < 0.18) {
      return;
    }
    if (!IsFootprintClear(cfg, cand, 0.025, 0.030)) {
      return;
    }
    for (const auto& existing : out) {
      if (std::hypot(existing.x - cand.x, existing.y - cand.y) < 0.025 &&
          std::abs(NormalizeAngle(existing.yaw - cand.yaw)) < 0.15) {
        return;
      }
    }
    out.push_back(cand);
  };

  for (double d : {0.24, 0.28, 0.21, 0.32}) {
    try_add(ordered[0], d, 0.0);
  }
  for (double lat : {-0.05, 0.05}) {
    for (double d : {0.24, 0.28}) {
      try_add(ordered[0], d, lat);
    }
  }
  for (size_t i = 1; i < ordered.size(); ++i) {
    for (double d : {0.24, 0.28, 0.21}) {
      try_add(ordered[i], d, 0.0);
    }
    for (double lat : {-0.05, 0.05}) {
      try_add(ordered[i], 0.25, lat);
    }
  }
  return out;
}

inline const BinSpec* FindBinForKind(const ArenaConfig& cfg, const std::string& raw_kind) {
  const std::string kind = CanonicalKind(raw_kind);
  for (const auto& b : cfg.bins) {
    if (b.bin_type == kind) {
      return &b;
    }
  }
  return nullptr;
}

}
