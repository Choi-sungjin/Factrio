#include "factrio_mission/viewpoint_planner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace factrio_mission
{

void ViewpointPlanner::load_templates(const std::string & json_path)
{
  std::ifstream f(json_path);
  if (!f) {
    throw std::runtime_error("cannot open view templates: " + json_path);
  }
  const auto j = nlohmann::json::parse(f);
  cell_ = j.at("meta").at("cell_m").get<double>();
  templates_.clear();
  for (const auto & t : j.at("templates")) {
    ViewTemplate v;
    v.pitch_deg = t.at("pitch_deg").get<double>();
    v.joint1_deg = t.at("joint1_deg").get<double>();
    const auto q = t.at("q").get<std::vector<double>>();
    const auto c = t.at("cam_xyz").get<std::vector<double>>();
    if (q.size() != 4 || c.size() != 3) {
      throw std::runtime_error("bad template in " + json_path);
    }
    std::copy(q.begin(), q.end(), v.q.begin());
    v.cam_x = c[0];
    v.cam_y = c[1];
    v.cam_z = c[2];
    for (const auto & p : t.at("points")) {
      v.points.push_back({p.at(0).get<float>(), p.at(1).get<float>()});
    }
    templates_.push_back(std::move(v));
  }
  if (templates_.empty() || cell_ <= 0) {
    throw std::runtime_error("no view templates in " + json_path);
  }
}

namespace
{

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Planning grid: the static map extent at the template spacing.
struct Plan
{
  double ox, oy, cell;
  int w, h;
  bool cell_of(double x, double y, int & r, int & c) const
  {
    c = static_cast<int>(std::floor((x - ox) / cell));
    r = static_cast<int>(std::floor((y - oy) / cell));
    return r >= 0 && c >= 0 && r < h && c < w;
  }
  int idx(int r, int c) const {return r * w + c;}
};

// Visit every source cell with its centre in planning coordinates.
template<class F>
void for_each_cell(const Grid & g, const Plan & P, F && f)
{
  for (int i = 0; i < g.height; ++i) {
    const double y = g.origin_y + (i + 0.5) * g.resolution;
    for (int j = 0; j < g.width; ++j) {
      const double x = g.origin_x + (j + 0.5) * g.resolution;
      int r, c;
      if (P.cell_of(x, y, r, c)) {
        f(P.idx(r, c), g.data[size_t(i) * g.width + j]);
      }
    }
  }
}

}  // namespace

ViewpointResult ViewpointPlanner::plan(
  const Grid & map, const Grid & coverage, const Grid * costmap,
  double robot_x, double robot_y, const ViewpointParams & p) const
{
  ViewpointResult res;
  if (!map.valid() || !coverage.valid()) {
    res.message = "no map / coverage";
    return res;
  }
  Plan P{map.origin_x, map.origin_y, cell_,
    static_cast<int>(std::ceil(map.width * map.resolution / cell_)),
    static_cast<int>(std::ceil(map.height * map.resolution / cell_))};
  const int N = P.w * P.h;
  const double cell_area = cell_ * cell_;

  // ---- resample inputs onto the planning grid
  std::vector<uint8_t> wall(N, 0), known(N, 0);
  std::vector<int> n_src(N, 0), n_unseen(N, 0);
  for_each_cell(map, P, [&](int k, int8_t v) {
      if (v >= 0) {known[k] = 1;}
      if (v >= p.occupied_threshold) {wall[k] = 1;}
    });
  for_each_cell(coverage, P, [&](int k, int8_t v) {
      ++n_src[k];
      if (v == p.unseen_value) {++n_unseen[k];}
    });
  std::vector<uint8_t> blocked(N, 0), no_stand(N, 0);  // costmap obstacle / robot centre not allowed
  if (costmap && costmap->valid()) {
    std::vector<uint8_t> seen_cm(N, 0);
    for_each_cell(*costmap, P, [&](int k, int8_t v) {
        seen_cm[k] = 1;
        if (v >= 100) {blocked[k] = 1;}
        if (v < 0 || v >= p.inscribed_cost) {no_stand[k] = 1;}
      });
    for (int k = 0; k < N; ++k) {
      if (!seen_cm[k]) {no_stand[k] = 1;}
    }
  }

  // weight: distance to static walls / bins / outside
  cv::Mat free8(P.h, P.w, CV_8U);
  for (int k = 0; k < N; ++k) {free8.data[k] = (known[k] && !wall[k]) ? 255 : 0;}
  cv::Mat dist;
  cv::distanceTransform(free8, dist, cv::DIST_L2, 3);
  std::vector<float> value(N, 0.0f);  // weighted unseen floor area (m^2) per planning cell
  double unseen_total = 0;
  for (int k = 0; k < N; ++k) {
    if (!free8.data[k] || n_src[k] == 0 || n_unseen[k] == 0) {continue;}
    const double d = dist.at<float>(k / P.w, k % P.w) * cell_;
    const double w = d < p.wall_zero_m ? 0.0 : (d < p.wall_near_m ? p.near_wall_weight : 1.0);
    value[k] = static_cast<float>(w * cell_area * n_unseen[k] / n_src[k]);
    unseen_total += value[k];
  }
  res.unseen_m2 = unseen_total;
  if (!costmap || !costmap->valid()) {
    for (int k = 0; k < N; ++k) {
      no_stand[k] = !free8.data[k] || dist.at<float>(k / P.w, k % P.w) * cell_ < p.robot_radius_m;
    }
  }

  // ---- travel distance from the robot (8-connected Dijkstra over standable cells)
  int r0, c0;
  if (!P.cell_of(robot_x, robot_y, r0, c0)) {
    res.message = "robot outside the map";
    return res;
  }
  const auto near_robot = [&](int r, int c) {
      return std::hypot((c - c0) * cell_, (r - r0) * cell_) <= p.start_free_radius_m;
    };
  std::vector<double> travel(N, std::numeric_limits<double>::infinity());
  using QE = std::pair<double, int>;
  std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
  travel[P.idx(r0, c0)] = 0;
  pq.push({0.0, P.idx(r0, c0)});
  static const int dr[8] = {-1, 1, 0, 0, -1, -1, 1, 1}, dc[8] = {0, 0, -1, 1, -1, 1, -1, 1};
  while (!pq.empty()) {
    const auto [d, k] = pq.top();
    pq.pop();
    if (d > travel[k]) {continue;}
    const int r = k / P.w, c = k % P.w;
    for (int n = 0; n < 8; ++n) {
      const int rr = r + dr[n], cc = c + dc[n];
      if (rr < 0 || cc < 0 || rr >= P.h || cc >= P.w) {continue;}
      const int kk = P.idx(rr, cc);
      if (no_stand[kk] && !near_robot(rr, cc)) {continue;}
      const double nd = d + (n < 4 ? 1.0 : M_SQRT2) * cell_;
      if (nd < travel[kk]) {
        travel[kk] = nd;
        pq.push({nd, kk});
      }
    }
  }

  // ---- line of sight: camera -> floor point, blocked where the ray is below an obstacle top
  const auto los = [&](double cx, double cy, double cz, double px, double py) {
      const double len = std::hypot(px - cx, py - cy);
      const int steps = static_cast<int>(len / (0.5 * cell_));
      for (int s = 1; s < steps - 1; ++s) {
        const double f = double(s) / steps;
        int r, c;
        if (!P.cell_of(cx + f * (px - cx), cy + f * (py - cy), r, c)) {continue;}
        const int k = P.idx(r, c);
        const double hgt = cz * (1.0 - f);
        if ((wall[k] && hgt < p.wall_height_m) || (blocked[k] && hgt < p.obstacle_height_m)) {
          return false;
        }
      }
      return true;
    };

  // ---- candidates
  res.grid_w = P.w;
  res.grid_h = P.h;
  res.grid_origin_x = P.ox;
  res.grid_origin_y = P.oy;
  res.grid_cell = cell_;
  res.score_grid.assign(N, kNaN);
  const int stride = std::max(1, static_cast<int>(std::lround(p.cand_step_m / cell_)));
  const int T = static_cast<int>(templates_.size());
  std::vector<int> stamp(N, -1);
  int stamp_id = 0;
  std::vector<std::vector<int>> frame_cells(T);
  double best = -std::numeric_limits<double>::infinity();
  ViewpointResult best_res;

  // standable grid cells + the robot's own cell (scan again in place; it may sit in inflation)
  std::vector<int> cands;
  for (int r = 0; r < P.h; r += stride) {
    for (int c = 0; c < P.w; c += stride) {
      const int k = P.idx(r, c);
      if (std::isfinite(travel[k]) && !no_stand[k]) {cands.push_back(k);}
    }
  }
  cands.push_back(P.idx(r0, c0));

  for (const int k : cands) {
    {
      const int r = k / P.w, c = k % P.w;
      const bool at_robot = (r == r0 && c == c0);
      const double bx = at_robot ? robot_x : P.ox + (c + 0.5) * cell_;
      const double by = at_robot ? robot_y : P.oy + (r + 0.5) * cell_;
      bool excluded = false;
      for (const auto & e : p.exclude) {
        if (std::hypot(bx - e[0], by - e[1]) <= e[2]) {excluded = true;}
      }
      if (excluded) {continue;}
      ++res.n_candidates;

      for (int yi = 0; yi < p.n_yaw; ++yi) {
        const double yaw = 2.0 * M_PI * yi / p.n_yaw;
        const double cs = std::cos(yaw), sn = std::sin(yaw);
        // cells each frame would newly see (unseen, weighted, line of sight), deduplicated per frame
        for (int t = 0; t < T; ++t) {
          const auto & v = templates_[t];
          auto & cells = frame_cells[t];
          cells.clear();
          ++stamp_id;
          const double cx = bx + cs * v.cam_x - sn * v.cam_y, cy = by + sn * v.cam_x + cs * v.cam_y;
          for (const auto & q : v.points) {
            const double px = bx + cs * q[0] - sn * q[1], py = by + sn * q[0] + cs * q[1];
            int pr, pc;
            if (!P.cell_of(px, py, pr, pc)) {continue;}
            const int pk = P.idx(pr, pc);
            if (value[pk] <= 0 || stamp[pk] == stamp_id) {continue;}
            stamp[pk] = stamp_id;
            if (los(cx, cy, v.cam_z, px, py)) {cells.push_back(pk);}
          }
        }
        // greedy frame selection on marginal gain
        ++stamp_id;
        const int taken_id = stamp_id;
        std::vector<char> used(T, 0);
        std::vector<int> frames;
        std::vector<double> gains;
        double gain = 0;
        while (true) {
          int bt = -1;
          double bg = p.min_frame_gain_m2;
          for (int t = 0; t < T; ++t) {
            if (used[t] || frame_cells[t].empty()) {continue;}
            double g = 0;
            for (int pk : frame_cells[t]) {if (stamp[pk] != taken_id) {g += value[pk];}}
            if (g > bg) {bg = g; bt = t;}
          }
          if (bt < 0) {break;}
          used[bt] = 1;
          for (int pk : frame_cells[bt]) {stamp[pk] = taken_id;}
          frames.push_back(bt);
          gains.push_back(bg);
          gain += bg;
        }
        if (frames.empty()) {continue;}
        // execution order: posture rings (far pitch first), joint1 ascending inside a ring
        std::vector<int> order(frames.size());
        for (size_t i = 0; i < order.size(); ++i) {order[i] = static_cast<int>(i);}
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const auto & A = templates_[frames[a]];
            const auto & B = templates_[frames[b]];
            return A.pitch_deg != B.pitch_deg ? A.pitch_deg < B.pitch_deg : A.joint1_deg < B.joint1_deg;
          });
        int rings = 0;
        double last_pitch = std::numeric_limits<double>::quiet_NaN();
        double j1_travel = 0, last_j1 = 0;
        for (int i : order) {
          const auto & v = templates_[frames[i]];
          if (v.pitch_deg != last_pitch) {++rings; last_pitch = v.pitch_deg; last_j1 = v.joint1_deg;}
          j1_travel += std::abs(v.joint1_deg - last_j1) * M_PI / 180.0;
          last_j1 = v.joint1_deg;
        }
        const double drive_s = travel[k] < 1e-6 ? 0.0 : travel[k] / p.drive_mps + p.drive_overhead_s;
        const double time_s = drive_s + frames.size() * p.frame_s + rings * p.ring_change_s + j1_travel;
        const double score = gain / time_s;
        float & sg = res.score_grid[k];
        if (std::isnan(sg) || score > sg) {sg = static_cast<float>(score);}
        if (gain >= p.min_gain_m2 && score > best) {
          best = score;
          best_res.found = true;
          best_res.x = bx;
          best_res.y = by;
          best_res.yaw = std::atan2(sn, cs);
          best_res.gain_m2 = gain;
          best_res.path_m = travel[k];
          best_res.est_time_s = time_s;
          best_res.score = score;
          best_res.frames.clear();
          best_res.frame_gain_m2.clear();
          for (int i : order) {
            best_res.frames.push_back(frames[i]);
            best_res.frame_gain_m2.push_back(gains[i]);
          }
        }
      }
    }
  }

  if (best_res.found) {
    res.found = true;
    res.x = best_res.x;
    res.y = best_res.y;
    res.yaw = best_res.yaw;
    res.gain_m2 = best_res.gain_m2;
    res.path_m = best_res.path_m;
    res.est_time_s = best_res.est_time_s;
    res.score = best_res.score;
    res.frames = std::move(best_res.frames);
    res.frame_gain_m2 = std::move(best_res.frame_gain_m2);
    res.message = "ok";
  } else {
    res.message = res.n_candidates == 0 ? "no reachable candidate" :
      "no viewpoint sees >= min_gain_m2 of unseen floor (search done)";
  }
  return res;
}

}  // namespace factrio_mission
