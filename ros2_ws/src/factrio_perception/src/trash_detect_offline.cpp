// Offline check of the trash detector on a tools/search_scan_check.py capture (no robot, no TF).
// Camera poses come from tools/search_scan_analyze.py (camera_poses_map.json: LiDAR/wall-fitted base pose
// + URDF FK of the measured joints), the map from the saved SLAM map yaml.
//
//   python3 tools/search_scan_analyze.py logs/search_check/<capture>
//   ros2 run factrio_perception trash_detect_offline --ros-args
//     --params-file ros2_ws/src/factrio_perception/config/trash_search.yaml
//     -p capture:=logs/search_check/<capture>
//     -p map_yaml:=ros2_ws/src/factrio_navigation/maps/project3_arena_real.yaml   (one line)
//
// Writes <capture>/trash_detect/: detections.json, NN_overlay.jpg, topdown.png

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>

#include "factrio_perception/trash_detector.hpp"
#include "factrio_perception/trash_detector_params.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace factrio_perception;

namespace
{
// map_server yaml (trinary, negate 0) -> OccupancyGrid values
bool load_map(const fs::path & yaml, GridMap & m)
{
  std::ifstream in(yaml);
  std::string line, image;
  double occ_th = 0.65, free_th = 0.196;
  while (std::getline(in, line)) {
    const auto c = line.find(':');
    if (c == std::string::npos) {continue;}
    const std::string k = line.substr(0, c);
    std::string v = line.substr(c + 1);
    if (k == "image") {image = v.substr(v.find_first_not_of(' '));}
    if (k == "resolution") {m.resolution = std::stod(v);}
    if (k == "occupied_thresh") {occ_th = std::stod(v);}
    if (k == "free_thresh") {free_th = std::stod(v);}
    if (k == "origin") {
      for (auto & ch : v) {if (ch == '[' || ch == ']' || ch == ',') {ch = ' ';}}
      std::istringstream s(v);
      s >> m.origin_x >> m.origin_y;
    }
  }
  const cv::Mat img = cv::imread((yaml.parent_path() / image).string(), cv::IMREAD_GRAYSCALE);
  if (img.empty()) {return false;}
  m.width = img.cols;
  m.height = img.rows;
  m.data.assign(size_t(m.width) * m.height, -1);
  for (int i = 0; i < m.height; ++i) {
    for (int j = 0; j < m.width; ++j) {
      const double p = (255.0 - img.at<uint8_t>(m.height - 1 - i, j)) / 255.0;   // image top = max y
      m.data[size_t(i) * m.width + j] = p > occ_th ? 100 : (p < free_th ? 0 : -1);
    }
  }
  return true;
}

Eigen::Isometry3d to_iso(const json & a)
{
  Eigen::Matrix4d M;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {M(r, c) = a[r][c].get<double>();}
  }
  Eigen::Isometry3d T;
  T.matrix() = M;
  return T;
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("trash_detect_offline");
  TrashDetector det(declare_detector_params(*node));
  TargetRegistry reg(node->declare_parameter("merge_radius_m", 0.06),
    node->declare_parameter("merge_max_m", 0.15));
  const fs::path cap = node->declare_parameter<std::string>("capture", "");
  const fs::path map_yaml = node->declare_parameter<std::string>("map_yaml", "");
  Intrinsics K;
  K.fx = node->declare_parameter("fx", 302.95);
  K.fy = node->declare_parameter("fy", 302.70);
  K.cx = node->declare_parameter("cx", 214.0);
  K.cy = node->declare_parameter("cy", 122.95);
  K.width = 424;
  K.height = 240;
  const auto log = node->get_logger();

  GridMap map;
  if (map_yaml.empty() || !load_map(map_yaml, map)) {
    RCLCPP_ERROR(log, "map_yaml '%s' not loaded", map_yaml.c_str());
    return 1;
  }
  det.set_map(map);
  std::ifstream pf(cap / "camera_poses_map.json");
  if (!pf) {
    RCLCPP_ERROR(log, "%s/camera_poses_map.json missing: run tools/search_scan_analyze.py first", cap.c_str());
    return 1;
  }
  const json poses = json::parse(pf);
  const fs::path out = cap / "trash_detect";
  fs::create_directories(out);

  std::vector<char> seen(map.data.size(), 0);
  json jframes = json::array();
  for (const auto & f : poses["frames"]) {
    const int idx = f["idx"];
    char name[32];
    std::snprintf(name, sizeof(name), "%02d", idx);
    const cv::Mat depth = cv::imread((cap / (std::string(name) + "_depth.png")).string(), cv::IMREAD_UNCHANGED);
    cv::Mat color = cv::imread((cap / (std::string(name) + "_color.jpg")).string());
    if (depth.empty()) {continue;}
    const auto r = det.detect(depth, K, to_iso(f["camera_in_map"]), to_iso(f["base_in_map"]));
    for (int k : r.seen_cells) {seen[k] = 1;}
    json jd = json::array();
    for (const auto & d : r.detections) {
      const int id = reg.add(d, std::string("f") + name);
      jd.push_back({{"target_id", id}, {"x_mm", std::lround(d.x * 1000)}, {"y_mm", std::lround(d.y * 1000)},
        {"height_mm", std::lround(d.height_m * 1000)}, {"length_mm", std::lround(d.length_m * 1000)},
        {"width_mm", std::lround(d.width_m * 1000)}, {"yaw_deg", std::lround(d.yaw_rad * 180.0 / M_PI)},
        {"n_pts", d.n_pts},
        {"range_mm", std::lround(d.range_m * 1000)}, {"touches_border", d.touches_border},
        {"bbox_px", {d.bbox_px.x, d.bbox_px.y, d.bbox_px.width, d.bbox_px.height}}});
      if (!color.empty()) {
        cv::rectangle(color, d.bbox_px, {0, 0, 255}, 2);
        char t[64];
        std::snprintf(t, sizeof(t), "#%d h%.0f r%.2f", id, d.height_m * 100, d.range_m);
        cv::putText(color, t, d.bbox_px.tl() + cv::Point(0, -3), cv::FONT_HERSHEY_SIMPLEX, 0.4,
          {0, 0, 255}, 1);
      }
    }
    if (!color.empty()) {cv::imwrite((out / (std::string(name) + "_overlay.jpg")).string(), color);}
    jframes.push_back({{"idx", idx}, {"floor_ok", r.floor_ok}, {"floor_tilt_deg", r.floor_tilt_deg},
      {"floor_offset_mm", std::lround(r.floor_offset_m * 1000)}, {"n_floor_pts", r.n_floor_pts},
      {"n_obstacle_pts", r.n_obstacle_pts}, {"detections", jd}});
    RCLCPP_INFO(log, "frame %s: floor %s tilt %.1f deg offset %+.0f mm, %zu detections", name,
      r.floor_ok ? "ok" : "FALLBACK", r.floor_tilt_deg, r.floor_offset_m * 1000, r.detections.size());
  }

  json jt = json::array();
  for (const auto & t : reg.targets()) {
    jt.push_back({{"id", t.id}, {"x_mm", std::lround(t.x * 1000)}, {"y_mm", std::lround(t.y * 1000)},
      {"height_mm", std::lround(t.height_m * 1000)}, {"length_mm", std::lround(t.length_m * 1000)},
      {"width_mm", std::lround(t.width_m * 1000)}, {"yaw_deg", std::lround(t.yaw_rad * 180.0 / M_PI)},
      {"n_obs", t.n_obs}, {"n_pts", t.n_pts},
      {"range_mm", std::lround(t.range_m * 1000)}, {"seen_in", t.seen_in}});
    RCLCPP_INFO(log, "target #%d: map (%+.3f, %+.3f) m, h %.0f mm, %.0fx%.0f mm, seen %d x, closest %.2f m",
      t.id, t.x, t.y, t.height_m * 1000, t.length_m * 1000, t.width_m * 1000, t.n_obs, t.range_m);
  }
  std::ofstream(out / "detections.json") << json{{"capture", cap.string()}, {"map", map_yaml.string()},
    {"unit", "mm (map frame)"}, {"frames", jframes}, {"targets", jt}}.dump(1);

  // top-down: map (grey), seen floor (green), targets (red, id)
  const int s = 8;
  cv::Mat top(map.height * s, map.width * s, CV_8UC3);
  for (int i = 0; i < map.height; ++i) {
    for (int j = 0; j < map.width; ++j) {
      const int8_t v = map.data[size_t(i) * map.width + j];
      cv::Vec3b c = v < 0 ? cv::Vec3b(90, 90, 90) : (v >= 65 ? cv::Vec3b(0, 0, 0) : cv::Vec3b(235, 235, 235));
      if (seen[size_t(i) * map.width + j] && v >= 0 && v < 65) {c = cv::Vec3b(170, 230, 170);}
      top(cv::Rect(j * s, (map.height - 1 - i) * s, s, s)).setTo(c);
    }
  }
  auto px = [&](double x, double y) {
      return cv::Point(static_cast<int>((x - map.origin_x) / map.resolution * s),
               static_cast<int>((map.height - (y - map.origin_y) / map.resolution) * s));
    };
  for (const auto & f : poses["frames"]) {
    const auto B = to_iso(f["base_in_map"]);
    cv::circle(top, px(B.translation().x(), B.translation().y()), 6, {255, 0, 0}, 2);
  }
  for (const auto & t : reg.targets()) {
    const int rad = std::max(3, static_cast<int>(t.length_m * 0.5 / map.resolution * s));
    cv::circle(top, px(t.x, t.y), rad, {0, 0, 255}, 2);
    cv::putText(top, "#" + std::to_string(t.id), px(t.x, t.y) + cv::Point(rad, -rad),
      cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 200}, 2);
  }
  cv::imwrite((out / "topdown.png").string(), top);
  RCLCPP_INFO(log, "%zu targets -> %s", reg.targets().size(), out.c_str());
  rclcpp::shutdown();
  return 0;
}
