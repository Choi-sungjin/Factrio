// ROS-free floor-trash detector for the search stage (unit-tested, also run offline on captures).
//
// One wrist-camera depth frame + the camera pose in the map at the frame stamp:
//   1. pixels -> map points (gripper mask, depth jumps and out-of-range depth dropped)
//   2. floor plane fitted around z = 0 (absorbs small arm/TF pitch errors)
//   3. points 2..30 cm above the floor, away from map walls/bins and outside the robot's own footprint,
//      binned on a 2 cm grid -> connected blobs -> size filter -> candidates (map frame, m)
// It only says "something stands on the floor here". GPT/VLA judge what it is after the approach.
//
// TargetRegistry merges candidates over the captures of one search (ids stay stable).

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

namespace factrio_perception
{

struct Intrinsics
{
  double fx{0}, fy{0}, cx{0}, cy{0};
  int width{0}, height{0};
};

// nav_msgs/OccupancyGrid layout: row-major from the origin corner, -1 unknown, 0..100 occupancy.
// The map yaw must be 0 (map_server / Cartographer maps are).
struct GridMap
{
  double resolution{0.05};
  double origin_x{0}, origin_y{0};
  int width{0}, height{0};
  std::vector<int8_t> data;

  bool valid() const {return width > 0 && height > 0 && data.size() == size_t(width) * size_t(height);}
  bool cell(double x, double y, int & i, int & j) const
  {
    j = static_cast<int>(std::floor((x - origin_x) / resolution));
    i = static_cast<int>(std::floor((y - origin_y) / resolution));
    return i >= 0 && j >= 0 && i < height && j < width;
  }
};

struct DetectorParams
{
  double min_range_m{0.15};          // D435 minimum depth
  double max_range_m{1.24};          // 13 px for a 53 mm can at fx 303 (sim-validated detection limit)
  double depth_jump_ratio{0.03};     // drop pixels next to a depth edge (flying pixels)
  double floor_band_m{0.04};         // initial floor points: |z| < band
  double floor_inlier_m{0.012};      // refit with |z - plane| < this
  int floor_min_pts{300};
  double floor_max_tilt_deg{4.0};    // steeper fit -> keep only the offset (z = c)
  double min_height_m{0.02};         // trash: above the floor plane by this much
  double max_height_m{0.30};
  double cell_m{0.02};
  int min_pts_cell{3};
  int min_blob_pts{25};
  double min_extent_m{0.03};
  double max_extent_m{0.35};
  double wall_margin_m{0.06};        // points this close to an occupied map cell are wall/bin
  double blob_wall_margin_m{0.12};   // blob centre this close to a map wall: divider ends, wall feet
  double max_trash_height_m{0.25};   // taller blobs are structures (posts, panels), not trash
  std::vector<std::array<double, 3>> exclude_circles;   // (x, y, r) map, m: fixed props not in the map
  bool reject_unknown{true};         // points on unknown map cells (outside the arena) are dropped
  // robot body in base_footprint (x_min, x_max, y_min, y_max) + margin: never report the robot itself
  std::array<double, 4> footprint{-0.205, 0.125, -0.16, 0.16};
  double self_margin_m{0.04};
  // gripper mask polygons in pixels of a `mask_width` wide image (scaled to the frame width)
  std::vector<std::vector<cv::Point2f>> mask_polygons;
  double mask_width{424.0};
  int stride{1};                     // pixel step (1 = every pixel)
};

struct Detection
{
  double x{0}, y{0};                 // map, m
  double height_m{0};
  double length_m{0}, width_m{0};
  double yaw_rad{0};                 // long side direction (map), (-pi/2, pi/2]
  int n_pts{0};
  double range_m{0};                 // camera -> centroid
  Eigen::Vector3d camera_point{Eigen::Vector3d::Zero()};  // centroid in the camera optical frame, m
  cv::Rect bbox_px;
  bool touches_border{false};        // blob cut by the image edge / gripper mask: may be partial
};

struct FrameResult
{
  std::vector<Detection> detections;
  bool floor_ok{false};
  double floor_tilt_deg{0};
  double floor_offset_m{0};          // plane z under the camera
  int n_floor_pts{0};
  int n_obstacle_pts{0};
  std::vector<int> seen_cells;       // map cell indices (i * width + j) with floor seen within max_range
};

class TrashDetector
{
public:
  explicit TrashDetector(DetectorParams p = {});
  void set_map(const GridMap & map);
  const GridMap & map() const {return map_;}
  const DetectorParams & params() const {return p_;}

  // depth: CV_16UC1 in mm, aligned to the color camera (K). T_map_cam: camera optical frame in the map.
  // T_map_base: base_footprint in the map (self filter).
  FrameResult detect(
    const cv::Mat & depth, const Intrinsics & K,
    const Eigen::Isometry3d & T_map_cam, const Eigen::Isometry3d & T_map_base);

private:
  cv::Mat gripper_mask(int w, int h);

  DetectorParams p_;
  GridMap map_;
  cv::Mat wall_dist_m_;              // CV_32F, distance to the nearest occupied cell (m)
  cv::Mat mask_cache_;
};

struct Target
{
  int id{-1};
  std::string status{"candidate"};
  double x{0}, y{0};
  double height_m{0}, length_m{0}, width_m{0};
  double yaw_rad{0};                 // long side direction of the longest footprint seen (map)
  int n_obs{0};
  int n_pts{0};
  double range_m{1e9};
  std::vector<std::string> seen_in;
};

class TargetRegistry
{
public:
  explicit TargetRegistry(double merge_radius_m = 0.06, double merge_max_m = 0.15)
  : merge_radius_m_(merge_radius_m), merge_max_m_(merge_max_m) {}

  // merge into the closest target within max(merge_radius, half the larger footprint) (<= merge_max);
  // returns the target id
  int add(const Detection & d, const std::string & label);
  bool set_status(int id, const std::string & status);
  void restore(const Target & t);   // reload a saved target (keeps its id)
  void clear() {targets_.clear(); next_id_ = 0;}
  const std::vector<Target> & targets() const {return targets_;}

private:
  double merge_radius_m_, merge_max_m_;
  std::vector<Target> targets_;
  int next_id_{0};
};

}  // namespace factrio_perception
