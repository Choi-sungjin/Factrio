// ROS-free next-best-view planner for the floor-trash search.
//
// Inputs (all map frame, m):
//   - static map (walls / bins: occupied >= 65, unknown -1)
//   - coverage grid from trash_search_node ~/coverage: cells == unseen_value are floor no capture saw yet
//   - live costmap (Nav2 global costmap as OccupancyGrid: 100 lethal, 99 inscribed, -1 unknown), optional:
//     where the robot centre may stand, and boxes / marked trash that block the camera's line of sight
//   - robot pose
//   - view templates (sim/tools/export_view_templates.py): per (search posture, joint1) the floor points the
//     wrist camera sees in base_footprint, with robot body, gripper mask and detection range already applied
//
// Everything is resampled onto one planning grid of the template spacing (4 cm). For every reachable
// candidate base pose (grid stride x n_yaw headings) the frames are chosen greedily by newly seen weighted
// floor (line of sight checked against walls and costmap obstacles); the candidate score is the search rate
//   gain_m2 / (travel_s + frames * frame_s + posture changes * ring_change_s + joint1 travel)
// (a fixed m^2-per-second penalty instead would pick a useless nearby view once little floor is left).
// Deterministic for the same inputs, so a bag replay recomputes the same choice.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace factrio_mission
{

// nav_msgs/OccupancyGrid layout (row-major from the origin corner, map yaw 0)
struct Grid
{
  double resolution{0.05};
  double origin_x{0}, origin_y{0};
  int width{0}, height{0};
  std::vector<int8_t> data;

  bool valid() const {return width > 0 && height > 0 && data.size() == size_t(width) * size_t(height);}
};

struct ViewTemplate
{
  double pitch_deg{0}, joint1_deg{0};
  std::array<double, 4> q{};               // joint1..joint4 (rad)
  double cam_x{0}, cam_y{0}, cam_z{0};     // camera optical centre in base_footprint
  std::vector<std::array<float, 2>> points;  // seen floor points in base_footprint
};

struct ViewpointParams
{
  double cand_step_m{0.08};           // candidate base positions (rounded to the planning grid)
  int n_yaw{4};                       // candidate base headings (joint1 already sweeps +-165 deg)
  int unseen_value{40};               // trash_search_node unscanned_value
  int occupied_threshold{65};         // static map
  int inscribed_cost{99};             // costmap value >= this: robot centre cannot stand there
  double robot_radius_m{0.22};        // used only without a costmap
  double start_free_radius_m{0.30};   // the robot may leave its own (inflated) cell
  double wall_zero_m{0.04};           // floor this close to a wall / bin: no trash centre fits (weight 0)
  double wall_near_m{0.15};
  double near_wall_weight{0.3};
  double wall_height_m{0.39};         // map obstacles (walls 0.39, bins 0.16: conservative)
  double obstacle_height_m{0.21};     // costmap-only obstacles (boxes 205 mm, marked trash)
  double min_frame_gain_m2{0.01};     // stop adding frames below this marginal gain
  // no viewpoint below this total gain -> search done. 0.03 sent the real robot to 5 viewpoints seeing 0.03-0.04 m^2 each
  // (x3-x7, ~3 min, two of them unreachable) -> 0.05 (x1 0.31 / x2 0.07 m^2 kept)
  double min_gain_m2{0.05};
  double drive_mps{0.15};
  double drive_overhead_s{3.0};       // stow arm, turn, settle
  double frame_s{0.7};                // settle + capture
  double ring_change_s{1.5};
  std::vector<std::array<double, 3>> exclude;  // (x, y, r): blocked / failed viewpoints
};

struct ViewpointResult
{
  bool found{false};
  std::string message;
  double x{0}, y{0}, yaw{0};
  double gain_m2{0};                  // weighted unseen floor the chosen frames see
  double unseen_m2{0};                // weighted unseen floor left (before this viewpoint)
  double path_m{0};
  double est_time_s{0};
  double score{0};                   // gain_m2 / est_time_s
  std::vector<int> frames;            // template indices, in execution order (posture, then joint1)
  std::vector<double> frame_gain_m2;  // marginal gain of each frame in that order
  int n_candidates{0};
  // best score per planning cell (debug / RViz), NaN where not a candidate
  std::vector<float> score_grid;
  int grid_w{0}, grid_h{0};
  double grid_origin_x{0}, grid_origin_y{0}, grid_cell{0};
};

class ViewpointPlanner
{
public:
  // throws std::runtime_error on a bad file
  void load_templates(const std::string & json_path);
  const std::vector<ViewTemplate> & templates() const {return templates_;}
  double template_cell() const {return cell_;}

  ViewpointResult plan(
    const Grid & map, const Grid & coverage, const Grid * costmap,
    double robot_x, double robot_y, const ViewpointParams & p) const;

private:
  std::vector<ViewTemplate> templates_;
  double cell_{0.04};
};

}  // namespace factrio_mission
