#include "recycling_interfaces/tools.hpp"
#include <cmath>
#include <map>
#include <vector>

namespace recycling {
struct Spec {
  const char *name;
  const char *description;
  std::vector<std::string> args;
};
static const std::vector<Spec> specs{
    {"get_rgb", "Current RGB camera JPEG.", {}},
    {"get_depth", "Grayscale depth image, scale and valid range.", {}},
    {"get_grasp_alignment", "Probe a visible object surface in the DEPTH image (u,v normalized 0..1, origin top left). dx,dy,dz are surface-to-grasp offsets in base axes, meters. Returns raw metric depth and estimated grasp point minus measured tip.", {"u","v","dx","dy","dz"}},
    {"close_gripper_at", "Recheck a visible carton pixel and close only within 12 mm of its estimated grasp center. Same arguments as get_grasp_alignment.", {"u","v","dx","dy","dz"}},
    {"move_arm_pitched", "Waffle MPX elbow-up approach with explicit downward pitch (radians). XYZ is the jaw midpoint in base meters. MoveIt checks collisions.", {"x","y","z","pitch"}},
    {"get_scan", "Minimum LiDAR range in each angular sector, meters.", {}},
    {"get_robot_pose", "Measured base pose in odom, meters and radians.", {}},
    {"get_joint_states", "Measured joint positions, revolute radians and prismatic meters.", {}},
    {"get_robot_status", "Local controller and sensor status.", {}},
    {"move", "Signed straight displacement in meters (max 0.20).", {"distance"}},
    {"approach_stowed", "Short forward precision approach, max 40 mm at 0.02 m/s, Isaac profile only. Reset arm first. Depth, lidar and stow guard run each tick.", {"distance"}},
    {"rotate", "Signed yaw increment in radians (max 0.60, positive left).", {"angle"}},
    {"stop", "Cancel current motion and hold position.", {}},
    {"get_map", "Occupancy grid in map frame.", {}},
    {"navigate_to", "Nearby mapped goal in meters and yaw radians (within 1 m).", {"x", "y", "yaw"}},
    {"move_arm", "End effector position in base_footprint meters.", {"x", "y", "z"}},
    {"move_arm_relative",
     "End effector delta along base axes in meters (max 0.05).",
     {"dx", "dy", "dz"}},
    {"open_gripper", "Open fingers.", {}},
    {"close_gripper", "Close fingers. Inspect grasp in the next image.", {}},
    {"reset_arm", "Return arm to SRDF home pose.", {}}};
bool is_motion(const std::string &n) { return !n.starts_with("get_") && n != "stop" && n != "_observe"; }
Json schemas(bool mcp) {
  Json result = Json::array();
  for (const auto &s : specs) {
    Json properties = Json::object();
    for (const auto &key : s.args)
      properties[key] = {{"type", "number"}};
    Json shape = {{"type", "object"},
                  {"properties", properties},
                  {"required", s.args},
                  {"additionalProperties", false}};
    Json item = {{"name", s.name}, {"description", s.description}};
    item[mcp ? "inputSchema" : "parameters"] = shape;
    if (!mcp) {
      item["type"] = "function";
      item["strict"] = true;
    }
    result.push_back(item);
  }
  return result;
}
void validate(const std::string &name, const Json &a) {
  if (name == "_observe" && a.is_object() && a.empty())
    return;
  auto it = std::find_if(specs.begin(), specs.end(), [&](const auto &s) { return name == s.name; });
  if (it == specs.end() || !a.is_object() || a.size() != it->args.size())
    throw std::runtime_error("unknown tool or invalid arguments");
  for (auto &k : it->args)
    if (!a.contains(k) || !a[k].is_number() || !std::isfinite(a[k].get<double>()))
      throw std::runtime_error("missing or non-finite " + k);
  if (name == "move" && std::abs(a.at("distance").get<double>()) > .20)
    throw std::runtime_error("distance limit");
  if (name == "approach_stowed" && (a.at("distance") <= 0 || a.at("distance") > .04))
    throw std::runtime_error("stowed approach distance limit");
  if (name == "get_grasp_alignment" || name == "close_gripper_at") {
    if (a.at("u") < 0 || a.at("u") > 1 || a.at("v") < 0 || a.at("v") > 1 ||
        std::hypot(a.at("dx").get<double>(),a.at("dy").get<double>(),a.at("dz").get<double>()) > .035)
      throw std::runtime_error("invalid depth pixel or grasp offset");
  }
  if (name == "move_arm_pitched") {
    validate("move_arm", {{"x",a["x"]},{"y",a["y"]},{"z",a["z"]}});
    if (std::abs(a.at("pitch").get<double>()) > 1.4)
      throw std::runtime_error("pitch limit");
  }
  if (name == "rotate" && std::abs(a.at("angle").get<double>()) > .60)
    throw std::runtime_error("angle limit");
  if (name == "navigate_to" && std::abs(a.at("yaw").get<double>()) > 3.142)
    throw std::runtime_error("yaw limit");
  if (name == "move_arm_relative" &&
      std::hypot(a.at("dx").get<double>(), a.at("dy").get<double>(), a.at("dz").get<double>()) > .05)
    throw std::runtime_error("arm step limit");
  if (name == "move_arm_pitched" && (a.at("pitch") < -.5 || a.at("pitch") > 1.5))
    throw std::runtime_error("pitch limit");
  if ((name == "move_arm" || name == "move_arm_pitched") && (std::hypot(a.at("x").get<double>(), a.at("y").get<double>()) > .42 ||
                             a.at("z") < .025 || a.at("z") > .48))
    throw std::runtime_error("arm workspace limit");
}
Json configuration(const std::string &filename) {
  std::ifstream f(filename);
  if (!f)
    throw std::runtime_error("cannot open config " + filename);
  Json c = Json::parse(f);
  for (auto [k, lo, hi] : std::vector<std::tuple<std::string, int, int>>{{"width", 32, 1280},
                                                                         {"height", 32, 720},
                                                                         {"jpeg_quality", 10, 95},
                                                                         {"api_timeout_ms", 500, 60000},
                                                                         {"interval_ms", 50, 60000},
                                                                         {"max_steps", 1, 10000},
                                                                         {"history_length", 1, 64}})
    if (!c.at(k).is_number_integer() || c[k] < lo || c[k] > hi)
      throw std::runtime_error("invalid config " + k);
  if (!c.at("dry_run").is_boolean() || !(c.at("backend") == "mock" || c.at("backend") == "ros"))
    throw std::runtime_error("invalid backend or dry_run");
  return c;
}
Json without_pixels(Json v) {
  if (v.is_object())
    for (auto &[k, x] : v.items())
      x = without_pixels(std::move(x));
  else if (v.is_array())
    for (auto &x : v)
      x = without_pixels(std::move(x));
  else if (v.is_string() && v.get_ref<const std::string &>().starts_with("data:image/"))
    return "[image omitted, " + std::to_string(v.get_ref<const std::string &>().size()) +
           " encoded characters]";
  return v;
}
Audit::Audit(const std::string &path) : stream_(path, std::ios::app) {
  if (!stream_)
    throw std::runtime_error("cannot open audit log");
}
void Audit::write(const std::string &event, const Json &payload) {
  std::lock_guard lock(mutex_);
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count();
  stream_ << Json{{"unix_ms", ms}, {"event", event}, {"payload", without_pixels(payload)}}.dump()
          << std::endl;
  if (!stream_)
    throw std::runtime_error("audit write failed");
}
Json Registry::call(const std::string &id, const std::string &name, const Json &args) {
  Json result = {{"success", false}, {"error", nullptr}, {"data", nullptr}};
  try {
    validate(name, args);
    if (name == "stop")
      backend_.stop();
    else {
      std::unique_lock lock(active_, std::try_to_lock);
      if (!lock.owns_lock())
        throw std::runtime_error("controller busy");
      if (is_motion(name)) {
        std::lock_guard ids(ids_mutex_);
        if (id.empty() || id.size() > 256 || issued_.size() >= 65536 || !issued_.insert(id).second)
          throw std::runtime_error("invalid, duplicate or exhausted command ID");
      }
      result["data"] = backend_.perform(name, args);
    }
    result["success"] = true;
  } catch (const std::exception &e) {
    backend_.stop();
    result["error"] = e.what();
  }
  result["state"] = backend_.status();
  return result;
}
} // namespace recycling
