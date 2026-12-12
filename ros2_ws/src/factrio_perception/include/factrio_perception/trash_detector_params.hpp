// Declares the TrashDetector parameters on a node (trash_search_node and trash_detect_offline share
// config/trash_search.yaml, so the offline check runs exactly what the robot runs).

#pragma once

#include <sstream>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "factrio_perception/trash_detector.hpp"

namespace factrio_perception
{

// "u,v u,v ..." -> polygon
inline std::vector<cv::Point2f> parse_polygon(const std::string & s)
{
  std::vector<cv::Point2f> poly;
  std::istringstream in(s);
  std::string tok;
  while (in >> tok) {
    const auto comma = tok.find(',');
    if (comma == std::string::npos) {continue;}
    poly.emplace_back(std::stof(tok.substr(0, comma)), std::stof(tok.substr(comma + 1)));
  }
  return poly;
}

inline DetectorParams declare_detector_params(rclcpp::Node & n)
{
  DetectorParams p;
  p.min_range_m = n.declare_parameter("detector.min_range_m", p.min_range_m);
  p.max_range_m = n.declare_parameter("detector.max_range_m", p.max_range_m);
  p.depth_jump_ratio = n.declare_parameter("detector.depth_jump_ratio", p.depth_jump_ratio);
  p.floor_band_m = n.declare_parameter("detector.floor_band_m", p.floor_band_m);
  p.floor_inlier_m = n.declare_parameter("detector.floor_inlier_m", p.floor_inlier_m);
  p.floor_min_pts = n.declare_parameter("detector.floor_min_pts", p.floor_min_pts);
  p.floor_max_tilt_deg = n.declare_parameter("detector.floor_max_tilt_deg", p.floor_max_tilt_deg);
  p.min_height_m = n.declare_parameter("detector.min_height_m", p.min_height_m);
  p.max_height_m = n.declare_parameter("detector.max_height_m", p.max_height_m);
  p.cell_m = n.declare_parameter("detector.cell_m", p.cell_m);
  p.min_pts_cell = n.declare_parameter("detector.min_pts_cell", p.min_pts_cell);
  p.min_blob_pts = n.declare_parameter("detector.min_blob_pts", p.min_blob_pts);
  p.min_extent_m = n.declare_parameter("detector.min_extent_m", p.min_extent_m);
  p.max_extent_m = n.declare_parameter("detector.max_extent_m", p.max_extent_m);
  p.wall_margin_m = n.declare_parameter("detector.wall_margin_m", p.wall_margin_m);
  p.blob_wall_margin_m = n.declare_parameter("detector.blob_wall_margin_m", p.blob_wall_margin_m);
  p.far_range_m = n.declare_parameter("detector.far_range_m", p.far_range_m);
  p.far_min_blob_pts = n.declare_parameter("detector.far_min_blob_pts", p.far_min_blob_pts);
  p.upright_min_height_m = n.declare_parameter("detector.upright_min_height_m", p.upright_min_height_m);
  p.max_trash_height_m = n.declare_parameter("detector.max_trash_height_m", p.max_trash_height_m);
  p.depth_scale = n.declare_parameter("detector.depth_scale", p.depth_scale);
  p.cam_joint1_offset_rad = n.declare_parameter("detector.cam_joint1_offset_deg", 0.0) * M_PI / 180.0;
  const auto ja = n.declare_parameter<std::vector<double>>(
    "detector.joint1_axis_xy", {p.joint1_axis_xy[0], p.joint1_axis_xy[1]});
  if (ja.size() == 2) {p.joint1_axis_xy = {ja[0], ja[1]};}
  const auto ex = n.declare_parameter<std::vector<double>>("detector.exclude_circles", std::vector<double>{});
  for (size_t k = 0; k + 2 < ex.size(); k += 3) {p.exclude_circles.push_back({ex[k], ex[k + 1], ex[k + 2]});}
  p.reject_unknown = n.declare_parameter("detector.reject_unknown", p.reject_unknown);
  const auto fp = n.declare_parameter<std::vector<double>>(
    "detector.footprint", {p.footprint[0], p.footprint[1], p.footprint[2], p.footprint[3]});
  if (fp.size() == 4) {p.footprint = {fp[0], fp[1], fp[2], fp[3]};}
  p.self_margin_m = n.declare_parameter("detector.self_margin_m", p.self_margin_m);
  p.mask_width = n.declare_parameter("detector.mask_width", p.mask_width);
  for (const auto & s : n.declare_parameter<std::vector<std::string>>(
      "detector.mask_polygons", std::vector<std::string>{}))
  {
    p.mask_polygons.push_back(parse_polygon(s));
  }
  p.stride = n.declare_parameter("detector.stride", p.stride);
  return p;
}

}  // namespace factrio_perception
