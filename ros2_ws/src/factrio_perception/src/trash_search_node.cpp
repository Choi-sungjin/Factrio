// Floor-trash search: depth candidates -> map-frame target registry (subscribe + services only;
// it never commands the robot). The mission moves the arm through the scan postures and calls
// ~/capture once the arm and base are still; GPT/VLA judge the class after the approach.
//
// Services
//   ~/capture (SearchCapture)  detect in the next /rgbd/frame (TF at the frame stamp), merge into registry
//                              odom -> base -> camera come packed in the frame (robot-side lookup), only
//                              map -> odom from the PC /tf; frames without the packed TF use the PC /tf
//   ~/mark    (MarkTarget)     picked | failed | skipped | candidate
//   ~/reset   (std_srvs/Trigger)  new run: clear the registry and the seen-floor mask
// Record: every change rewrites <save_dir>/<run_id>.json (registry + per-capture detections, map frame,
// mm); resume_file reloads such a file at start-up (a restarted node keeps the search result).
// Topics
//   ~/detections (TrashTargets)  per capture, raw detections (bag: recompute the merge offline)
//   ~/targets    (TrashTargets)  merged registry, transient_local
//   ~/coverage   (OccupancyGrid) RViz / record: targets = 100 (not picked), floor never seen in a
//                                capture = unscanned_value, else 0; transient_local. Nav2 does not use
//                                it: factrio_navigation/TrashMarkLayer draws ~/targets into the costmaps.
//   ~/markers    (MarkerArray)   RViz

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/exceptions.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <nav_msgs/msg/occupancy_grid.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_interfaces/msg/trash_targets.hpp"
#include "factrio_interfaces/srv/mark_target.hpp"
#include "factrio_interfaces/srv/search_capture.hpp"
#include "factrio_perception/trash_detector.hpp"
#include "factrio_perception/trash_detector_params.hpp"

using namespace std::chrono_literals;
using factrio_interfaces::msg::RgbdFrame;
using factrio_interfaces::msg::TrashTarget;
using factrio_interfaces::msg::TrashTargets;
using factrio_interfaces::srv::MarkTarget;
using factrio_interfaces::srv::SearchCapture;

namespace factrio_perception
{

class TrashSearchNode : public rclcpp::Node
{
public:
  TrashSearchNode()
  : Node("trash_search_node"),
    det_(declare_detector_params(*this)),
    reg_(declare_parameter("merge_radius_m", 0.06), declare_parameter("merge_max_m", 0.15))
  {
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    camera_frame_ = declare_parameter<std::string>("camera_frame", "");   // "" -> frame header
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    tf_timeout_s_ = declare_parameter("tf_timeout_s", 0.5);
    max_tf_lag_s_ = declare_parameter("max_tf_lag_s", 6.0);
    use_frame_tf_ = declare_parameter("use_frame_tf", true);
    target_radius_m_ = declare_parameter("target_radius_m", 0.06);
    unscanned_value_ = declare_parameter("unscanned_value", 40);
    save_dir_ = declare_parameter<std::string>("save_dir", "");
    const auto resume = declare_parameter<std::string>("resume_file", "");
    if (!resume.empty()) {load(resume);}

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    sub_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    srv_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions so;
    so.callback_group = sub_group_;

    const auto latched = rclcpp::QoS(1).transient_local().reliable();
    det_pub_ = create_publisher<TrashTargets>("~/detections", 10);
    targets_pub_ = create_publisher<TrashTargets>("~/targets", latched);
    coverage_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("~/coverage", latched);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/markers", latched);

    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      declare_parameter<std::string>("map_topic", "/map"), latched,
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) {on_map(*m);}, so);
    frame_topic_ = declare_parameter<std::string>("frame_topic", "/rgbd/frame");
    frame_sub_opts_ = so;
    // /rgbd/frame over Wi-Fi only around captures: subscribed on the first ~/capture, dropped after
    // frame_idle_s without one, so nothing streams while the robot drives (odom / scan got dropped, 12/04)
    frame_on_demand_ = declare_parameter<bool>("frame_on_demand", true);
    frame_idle_s_ = declare_parameter<double>("frame_idle_s", 12.0);
    if (!frame_on_demand_) {
      ensure_frame_sub();
    } else {
      idle_timer_ = create_wall_timer(std::chrono::milliseconds(500), [this]() {
          std::lock_guard<std::mutex> lk(frame_sub_mutex_);
          if (frame_sub_ && capturing_ == 0 && std::chrono::steady_clock::now() - last_capture_ >
            std::chrono::duration<double>(frame_idle_s_))
          {
            frame_sub_.reset();
            RCLCPP_INFO(get_logger(), "no capture for %.1f s: %s unsubscribed", frame_idle_s_, frame_topic_.c_str());
          }
        }, sub_group_);
    }

    capture_srv_ = create_service<SearchCapture>(
      "~/capture", [this](const SearchCapture::Request::SharedPtr q, SearchCapture::Response::SharedPtr r) {
        on_capture(*q, *r);
      }, rclcpp::ServicesQoS(), srv_group_);
    mark_srv_ = create_service<MarkTarget>(
      "~/mark", [this](const MarkTarget::Request::SharedPtr q, MarkTarget::Response::SharedPtr r) {
        std::lock_guard<std::mutex> lk(det_mutex_);
        r->success = reg_.set_status(q->id, q->status);
        r->message = r->success ? "target #" + std::to_string(q->id) + " -> " + q->status : "unknown id";
        RCLCPP_INFO(get_logger(), "%s", r->message.c_str());
        publish_registry();
        save();
      }, rclcpp::ServicesQoS(), srv_group_);
    reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "~/reset", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
      std_srvs::srv::Trigger::Response::SharedPtr r) {
        {
          std::lock_guard<std::mutex> lk(det_mutex_);
          reg_.clear();
          held_.clear();
          captures_ = nlohmann::json::array();
          run_id_.clear();
          std::fill(seen_.begin(), seen_.end(), 0);
          scanned_ = false;
          r->success = true;
          r->message = "registry and seen floor cleared";
          publish_registry();
        }
        // Pre-warm /rgbd/frame subscription at mission reset so Wi-Fi FastDDS EDP matches while the arm moves to v1_00!
        ensure_frame_sub();
      }, rclcpp::ServicesQoS(), srv_group_);

    // Registered bins (mission_node, tags read up close = n_obs > 0): the detector drops blobs inside their real
    // 246 x 196 mm boxes (+ bin_box_margin_m) instead of the fixed exclude circles at the slots, so trash right in
    // front of a bin is a candidate (scenario S18). Blobs the circles dropped before are re-checked now.
    bin_box_margin_m_ = declare_parameter<double>("bin_box_margin_m", 0.03);
    bin_sub_ = create_subscription<TrashTargets>(
      declare_parameter<std::string>("bin_marks_topic", "/mission/bin_marks"), latched,
      [this](TrashTargets::ConstSharedPtr m) {on_bin_marks(*m);}, so);

    // Mark floor around a point as unseen again (map frame, point.z = radius m): mission_node after a carried item
    // was lost and not found nearby, so the viewpoint planner sends the robot to look there again.
    forget_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      "~/forget_area", 10, [this](geometry_msgs::msg::PointStamped::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lk(det_mutex_);
        if (!have_map_) {return;}
        const auto & map = det_.map();
        const double rad = m->point.z;
        const int n = static_cast<int>(std::ceil(rad / map.resolution));
        int ci, cj, cleared = 0;
        if (!map.cell(m->point.x, m->point.y, ci, cj)) {return;}
        for (int di = -n; di <= n; ++di) {
          for (int dj = -n; dj <= n; ++dj) {
            const int i = ci + di, j = cj + dj;
            if (i < 0 || j < 0 || i >= map.height || j >= map.width) {continue;}
            if (std::hypot(di, dj) * map.resolution > rad) {continue;}
            char & c = seen_[size_t(i) * map.width + j];
            cleared += c ? 1 : 0;
            c = 0;
          }
        }
        RCLCPP_INFO(get_logger(), "forget_area (%.2f, %.2f) r %.2f m: %d seen cells unseen again",
          m->point.x, m->point.y, rad, cleared);
        publish_registry();
      });

    if (!reg_.targets().empty()) {publish_registry();}   // resumed: costmaps get it before the map arrives
    RCLCPP_INFO(get_logger(), "trash_search_node ready (max range %.2f m, min height %.0f mm)",
      det_.params().max_range_m, det_.params().min_height_m * 1000);
  }

private:
  void on_map(const nav_msgs::msg::OccupancyGrid & m)
  {
    std::lock_guard<std::mutex> lk(det_mutex_);
    GridMap g;
    g.resolution = m.info.resolution;
    g.origin_x = m.info.origin.position.x;
    g.origin_y = m.info.origin.position.y;
    g.width = static_cast<int>(m.info.width);
    g.height = static_cast<int>(m.info.height);
    g.data.assign(m.data.begin(), m.data.end());
    det_.set_map(g);
    map_info_ = m.info;
    map_header_ = m.header;
    seen_.assign(g.data.size(), 0);
    have_map_ = true;
    RCLCPP_INFO(get_logger(), "map %dx%d @ %.3f m", g.width, g.height, g.resolution);
    publish_registry();
  }

  // How a capture's map pose was found (recorded per capture: offline recompute / bag check)
  struct TfUsed
  {
    std::string mode = "stamp";   // frame | frame_map_latest (packed robot TF) | stamp | map_latest | latest
    double lag_s = 0.0;           // frame stamp - stamp of the robot-side TF used (latest mode)
  };

  // map <- frame at the frame stamp. The frame (RPi clock) can be newer than the last map-chain TF on the PC
  // (RPi-PC clock skew / Wi-Fi delay; 12/04 log: "extrapolation into the future", 1.0-4.7 s), so:
  //   1. whole chain at the stamp
  //   2. map -> odom latest (slow AMCL correction, as Nav2 does) * odom -> frame at the stamp
  //   3. odom -> frame latest too, only if it is <= max_tf_lag_s from the stamp: the mission captures
  //      with base and arm still (wait_arm_still), so the latest robot TF is the same pose
  bool lookup(const std::string & frame, const rclcpp::Time & stamp, Eigen::Isometry3d & T, TfUsed & used,
    std::string & err)
  {
    try {
      T = tf2::transformToEigen(tf_buffer_->lookupTransform(
          map_frame_, frame, stamp, rclcpp::Duration::from_seconds(tf_timeout_s_)));
      used = TfUsed{};
      return true;
    } catch (const tf2::TransformException & e) {
      err = e.what();
    }
    try {
      const Eigen::Isometry3d T_map_odom = tf2::transformToEigen(
        tf_buffer_->lookupTransform(map_frame_, odom_frame_, tf2::TimePointZero));
      try {
        T = T_map_odom * tf2::transformToEigen(tf_buffer_->lookupTransform(odom_frame_, frame, stamp));
        used = {"map_latest", 0.0};
        return true;
      } catch (const tf2::ExtrapolationException &) {
        const auto latest = tf_buffer_->lookupTransform(odom_frame_, frame, tf2::TimePointZero);
        const double lag = (stamp - rclcpp::Time(latest.header.stamp, stamp.get_clock_type())).seconds();
        if (std::abs(lag) > max_tf_lag_s_) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), " | latest %s -> %s is %.2f s from the frame (max_tf_lag_s %.1f)",
            odom_frame_.c_str(), frame.c_str(), lag, max_tf_lag_s_);
          err += buf;
          return false;
        }
        T = T_map_odom * tf2::transformToEigen(latest);
        used = {"latest", lag};
        return true;
      }
    } catch (const tf2::TransformException & e2) {
      err += std::string(" | fallback: ") + e2.what();
      return false;
    }
  }

  // map <- base and map <- camera from the robot TF packed in the frame (rgbd_relay_node looked it up on the
  // robot at the frame stamp, so it never lags the image). Only the slow map -> odom (AMCL) comes from the PC
  // /tf: at the stamp if it is there, else the latest. lag_s = stamp - that map -> odom stamp (latest only).
  bool frame_tf(const RgbdFrame & f, Eigen::Isometry3d & T_map_cam, Eigen::Isometry3d & T_map_base, TfUsed & used,
    std::string & err)
  {
    if (f.base_to_camera.child_frame_id.empty() || f.odom_to_base.child_frame_id.empty()) {
      err = "no TF packed in the frame";
      return false;
    }
    if (f.odom_to_base.header.frame_id != odom_frame_ || f.odom_to_base.child_frame_id != base_frame_ ||
      f.base_to_camera.header.frame_id != base_frame_)
    {
      err = "packed TF frames " + f.odom_to_base.header.frame_id + " -> " + f.odom_to_base.child_frame_id + " -> " +
        f.base_to_camera.child_frame_id + " do not match " + odom_frame_ + " -> " + base_frame_;
      return false;
    }
    const rclcpp::Time stamp(f.header.stamp);
    geometry_msgs::msg::TransformStamped map_odom;
    try {
      map_odom = tf_buffer_->lookupTransform(map_frame_, odom_frame_, stamp);
      used = {"frame", 0.0};
    } catch (const tf2::TransformException &) {
      try {
        map_odom = tf_buffer_->lookupTransform(map_frame_, odom_frame_, tf2::TimePointZero);
      } catch (const tf2::TransformException & e) {
        err = std::string("map -> odom: ") + e.what();
        return false;
      }
      used = {"frame_map_latest", (stamp - rclcpp::Time(map_odom.header.stamp, stamp.get_clock_type())).seconds()};
    }
    T_map_base = tf2::transformToEigen(map_odom) * tf2::transformToEigen(f.odom_to_base);
    T_map_cam = T_map_base * tf2::transformToEigen(f.base_to_camera);
    return true;
  }

  bool ensure_frame_sub()
  {
    std::lock_guard<std::mutex> lk(frame_sub_mutex_);
    last_capture_ = std::chrono::steady_clock::now();
    if (frame_sub_) {return frame_sub_->get_publisher_count() == 0;}
    frame_sub_ = create_subscription<RgbdFrame>(
      frame_topic_, rclcpp::QoS(2).best_effort(),
      [this](RgbdFrame::ConstSharedPtr f) {
        std::lock_guard<std::mutex> lk(frame_mutex_);
        frame_ = f;
        ++frame_seq_;
        frame_cv_.notify_all();
      }, frame_sub_opts_);
    RCLCPP_INFO(get_logger(), "capture requested: %s subscribed", frame_topic_.c_str());
    return true;
  }

  void on_capture(const SearchCapture::Request & q, SearchCapture::Response & r)
  {
    struct Busy
    {
      TrashSearchNode * n;
      explicit Busy(TrashSearchNode * node) : n(node) {++n->capturing_;}
      ~Busy() {--n->capturing_; std::lock_guard<std::mutex> lk(n->frame_sub_mutex_); n->last_capture_ = std::chrono::steady_clock::now();}
    } busy(this);
    const bool need_discovery = ensure_frame_sub();
    // Over Wi-Fi FastDDS with ~300 active Nav2 endpoints, a brand-new subscription can take 10-18 s for UDP EDP matching
    const double base_timeout = (q.timeout_s > 0 ? q.timeout_s : 5.0) + 2.0;
    const double timeout = need_discovery ? std::max(base_timeout, 22.0) : base_timeout;
    RgbdFrame::ConstSharedPtr f;
    {
      std::unique_lock<std::mutex> lk(frame_mutex_);
      const uint64_t want = frame_seq_ + std::max(0, q.skip_frames) + 1;
      frame_cv_.wait_for(lk, std::chrono::duration<double>(timeout), [&] {return frame_seq_ >= want;});
      if (frame_seq_ >= want) {f = frame_;}
    }
    if (!f) {
      r.message = "no /rgbd/frame within " + std::to_string(timeout) + " s";
      RCLCPP_WARN(get_logger(), "capture %s: %s", q.label.c_str(), r.message.c_str());
      return;
    }
    r.frame_stamp = f->header.stamp;
    const cv::Mat depth = cv::imdecode(cv::Mat(1, static_cast<int>(f->depth.data.size()), CV_8UC1,
        const_cast<uint8_t *>(f->depth.data.data())), cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {
      r.message = "depth png decode failed";
      return;
    }
    const auto & ci = f->camera_info;
    Intrinsics K;
    const double s = ci.width > 0 ? double(depth.cols) / ci.width : 1.0;   // relay may downscale
    K.fx = ci.k[0] * s; K.fy = ci.k[4] * s; K.cx = ci.k[2] * s; K.cy = ci.k[5] * s;
    K.width = depth.cols; K.height = depth.rows;

    const rclcpp::Time stamp(f->header.stamp);
    Eigen::Isometry3d T_map_cam, T_map_base;
    std::string err;
    TfUsed tf_cam, tf_base;
    const std::string cam = camera_frame_.empty() ? f->header.frame_id : camera_frame_;
    const bool packed = use_frame_tf_ && camera_frame_.empty() && frame_tf(*f, T_map_cam, T_map_base, tf_cam, err);
    if (use_frame_tf_ && !packed) {
      RCLCPP_WARN(get_logger(), "capture %s: packed frame TF not used (%s); PC /tf", q.label.c_str(), err.c_str());
      err.clear();
    }
    if (!packed &&
      (!lookup(cam, stamp, T_map_cam, tf_cam, err) || !lookup(base_frame_, stamp, T_map_base, tf_base, err)))
    {
      r.message = "TF at frame stamp unavailable: " + err;
      RCLCPP_WARN(get_logger(), "capture %s: %s", q.label.c_str(), r.message.c_str());
      return;
    }

    std::lock_guard<std::mutex> lk(det_mutex_);
    if (!q.run_id.empty()) {run_id_ = q.run_id;}
    if (!have_map_) {RCLCPP_WARN(get_logger(), "capture %s without a map: no wall filter", q.label.c_str());}
    const FrameResult fr = det_.detect(depth, K, T_map_cam, T_map_base);
    for (int k : fr.seen_cells) {if (k < static_cast<int>(seen_.size())) {seen_[k] = 1;}}
    scanned_ = true;

    TrashTargets dm;
    dm.header.frame_id = map_frame_;
    dm.header.stamp = f->header.stamp;
    dm.label = q.label;
    r.query_target_id = -1;
    r.query_distance_m = -1.0;
    const double qrad = q.query_radius_m > 0 ? q.query_radius_m : 0.08;
    for (const auto & d : fr.circle_held) {
      held_.push_back({d, q.label});
      RCLCPP_INFO(get_logger(), "%s: blob at (%.0f, %.0f) mm held (bin exclusion circle, no bin box there yet)",
        q.label.c_str(), d.x * 1000, d.y * 1000);
    }
    for (const auto & d : fr.detections) {
      const int id = reg_.add(d, q.label);
      const double qd = std::hypot(d.x - q.query_x, d.y - q.query_y);
      if (q.has_query && qd <= qrad + 0.5 * d.length_m && (r.query_distance_m < 0 || qd < r.query_distance_m)) {
        r.query_target_id = id;
        r.query_distance_m = qd;
      }
      TrashTarget t;
      t.id = -1;
      t.status = d.touches_border ? "partial" : "full";
      t.position.x = d.x;
      t.position.y = d.y;
      t.height_m = d.height_m;
      t.length_m = d.length_m;
      t.width_m = d.width_m;
      t.yaw_rad = d.yaw_rad;
      t.n_obs = 1;
      t.n_pts = d.n_pts;
      t.range_m = d.range_m;
      t.seen_in.push_back(q.label);
      dm.targets.push_back(t);
    }
    det_pub_->publish(dm);
    publish_registry();
    nlohmann::json jd = nlohmann::json::array();
    for (const auto & t : dm.targets) {
      jd.push_back({{"x_mm", std::lround(t.position.x * 1000)}, {"y_mm", std::lround(t.position.y * 1000)},
        {"height_mm", std::lround(t.height_m * 1000)}, {"length_mm", std::lround(t.length_m * 1000)},
        {"width_mm", std::lround(t.width_m * 1000)}, {"yaw_deg", std::lround(t.yaw_rad * 180.0 / M_PI)},
        {"n_pts", t.n_pts}, {"range_mm", std::lround(t.range_m * 1000)},
        {"view", t.status}});
    }
    captures_.push_back({{"label", q.label}, {"stamp", rclcpp::Time(f->header.stamp).seconds()},
      {"floor_ok", fr.floor_ok}, {"floor_tilt_deg", fr.floor_tilt_deg},
      {"floor_offset_mm", std::lround(fr.floor_offset_m * 1000)}, {"tf_mode", tf_cam.mode},
      {"tf_lag_ms", std::lround(tf_cam.lag_s * 1000)}, {"detections", jd}});
    save();

    if (q.has_query) {r.query_seen_ratio = query_seen_ratio(fr, q.query_x, q.query_y, qrad, r.query_target_id >= 0);}
    r.success = true;
    r.n_detections = static_cast<int>(fr.detections.size());
    r.n_targets = static_cast<int>(reg_.targets().size());
    r.floor_tilt_deg = fr.floor_tilt_deg;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: %d detections, %d targets, floor %s tilt %.1f deg offset %+.0f mm",
      q.label.c_str(), r.n_detections, r.n_targets, fr.floor_ok ? "ok" : "FALLBACK", fr.floor_tilt_deg,
      fr.floor_offset_m * 1000);
    r.message = buf;
    if (tf_cam.mode != "stamp" && tf_cam.mode != "frame") {
      std::snprintf(buf, sizeof(buf), " | TF %s lag %.0f ms", tf_cam.mode.c_str(), tf_cam.lag_s * 1000);
      r.message += buf;
    }
    if (q.has_query) {
      std::snprintf(buf, sizeof(buf), " | spot (%.0f, %.0f) mm: %s, seen %.0f%%", q.query_x * 1000, q.query_y * 1000,
        r.query_target_id >= 0 ? ("object #" + std::to_string(r.query_target_id)).c_str() : "nothing", r.query_seen_ratio * 100);
      r.message += buf;
    }
    RCLCPP_INFO(get_logger(), "%s", buf);
  }

  void on_bin_marks(const TrashTargets & m)
  {
    std::vector<ExcludeBox> boxes;
    for (const auto & t : m.targets) {
      if (t.n_obs <= 0) {continue;}   // far read / inferred slot: pose too rough for a tight box, the circle stays
      boxes.push_back({t.position.x, t.position.y, t.yaw_rad, 0.5 * t.length_m + bin_box_margin_m_,
        0.5 * t.width_m + bin_box_margin_m_});
    }
    std::lock_guard<std::mutex> lk(det_mutex_);
    det_.set_exclude_boxes(boxes);
    int promoted = 0;
    for (auto it = held_.begin(); it != held_.end(); ) {
      const auto & d = it->first;
      bool in_box = false;
      for (const auto & b : boxes) {in_box = in_box || b.contains(d.x, d.y);}
      if (in_box) {
        it = held_.erase(it);   // it was the bin
      } else if (!det_.in_active_circle(d.x, d.y)) {
        const int id = reg_.add(d, it->second);
        RCLCPP_INFO(get_logger(), "held blob (%.0f, %.0f) mm from %s is outside the bin boxes -> target #%d",
          d.x * 1000, d.y * 1000, it->second.c_str(), id);
        ++promoted;
        it = held_.erase(it);
      } else {
        ++it;
      }
    }
    RCLCPP_INFO(get_logger(), "bin boxes: %zu registered (of %zu marks), %d held blob(s) promoted, %zu still held",
      boxes.size(), m.targets.size(), promoted, held_.size());
    if (promoted > 0) {
      publish_registry();
      save();
    }
  }

  // det_mutex_ held
  void publish_registry()
  {
    const auto stamp = now();
    TrashTargets tm;
    tm.header.frame_id = map_frame_;
    tm.header.stamp = stamp;
    tm.label = "registry";
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear);
    for (const auto & t : reg_.targets()) {
      TrashTarget m;
      m.id = t.id;
      m.status = t.status;
      m.position.x = t.x;
      m.position.y = t.y;
      m.height_m = t.height_m;
      m.length_m = t.length_m;
      m.width_m = t.width_m;
      m.yaw_rad = t.yaw_rad;
      m.n_obs = t.n_obs;
      m.n_pts = t.n_pts;
      m.range_m = t.range_m;
      m.seen_in = t.seen_in;
      tm.targets.push_back(m);

      visualization_msgs::msg::Marker c;
      c.header = tm.header;
      c.ns = "trash";
      c.id = t.id;
      c.type = visualization_msgs::msg::Marker::CYLINDER;
      c.pose.position.x = t.x;
      c.pose.position.y = t.y;
      c.pose.position.z = 0.5 * t.height_m;
      c.pose.orientation.w = 1.0;
      c.scale.x = c.scale.y = std::max(0.04, t.length_m);
      c.scale.z = std::max(0.02, t.height_m);
      c.color.a = 0.7f;
      c.color.r = t.status == "picked" ? 0.2f : 1.0f;
      c.color.g = t.status == "picked" ? 0.8f : (t.status == "candidate" ? 0.2f : 0.6f);
      c.color.b = 0.2f;
      ma.markers.push_back(c);
      auto txt = c;
      txt.ns = "trash_label";
      txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      txt.pose.position.z = t.height_m + 0.06;
      txt.scale.z = 0.05;
      txt.color.r = txt.color.g = txt.color.b = 1.0f;
      txt.color.a = 1.0f;
      txt.text = "#" + std::to_string(t.id) + " " + t.status;
      ma.markers.push_back(txt);
    }
    targets_pub_->publish(tm);
    marker_pub_->publish(ma);

    if (!have_map_) {return;}
    nav_msgs::msg::OccupancyGrid g;
    g.header.frame_id = map_frame_;
    g.header.stamp = stamp;
    g.info = map_info_;
    const auto & map = det_.map();
    g.data.assign(map.data.size(), 0);
    if (scanned_ && unscanned_value_ > 0) {
      for (size_t k = 0; k < g.data.size(); ++k) {
        if (map.data[k] >= 0 && map.data[k] < 65 && !seen_[k]) {g.data[k] = static_cast<int8_t>(unscanned_value_);}
      }
    }
    for (const auto & t : reg_.targets()) {
      if (t.status == "picked" || t.status == "gone") {continue;}
      const double rad = std::max(target_radius_m_, 0.5 * t.length_m);
      const int n = static_cast<int>(std::ceil(rad / map.resolution));
      int ci, cj;
      if (!map.cell(t.x, t.y, ci, cj)) {continue;}
      for (int di = -n; di <= n; ++di) {
        for (int dj = -n; dj <= n; ++dj) {
          const int i = ci + di, j = cj + dj;
          if (i < 0 || j < 0 || i >= map.height || j >= map.width) {continue;}
          if (std::hypot(di, dj) * map.resolution <= rad) {g.data[size_t(i) * map.width + j] = 100;}
        }
      }
    }
    coverage_pub_->publish(g);
  }

  // free map cells within `rad` of (x, y) that this capture saw as floor; with an object there, its own
  // cells count as seen (the floor under it is hidden by it)
  double query_seen_ratio(const FrameResult & fr, double x, double y, double rad, bool object_found)
  {
    if (object_found) {return 1.0;}
    const auto & m = det_.map();
    if (!m.valid()) {return 0.0;}
    std::vector<char> seen(m.data.size(), 0);
    for (int k : fr.seen_cells) {seen[k] = 1;}
    int ci, cj, n = 0, s = 0;
    if (!m.cell(x, y, ci, cj)) {return 0.0;}
    const int rc = static_cast<int>(std::ceil(rad / m.resolution));
    for (int di = -rc; di <= rc; ++di) {
      for (int dj = -rc; dj <= rc; ++dj) {
        const int i = ci + di, j = cj + dj;
        if (i < 0 || j < 0 || i >= m.height || j >= m.width || std::hypot(di, dj) * m.resolution > rad) {continue;}
        const size_t k = size_t(i) * m.width + j;
        if (m.data[k] < 0 || m.data[k] >= 65) {continue;}
        ++n;
        s += seen[k];
      }
    }
    return n > 0 ? double(s) / n : 0.0;
  }

  // det_mutex_ held (or constructor)
  void save()
  {
    if (save_dir_.empty()) {return;}
    namespace fs = std::filesystem;
    nlohmann::json jt = nlohmann::json::array();
    for (const auto & t : reg_.targets()) {
      jt.push_back({{"id", t.id}, {"status", t.status}, {"x_mm", std::lround(t.x * 1000)},
        {"y_mm", std::lround(t.y * 1000)}, {"height_mm", std::lround(t.height_m * 1000)},
        {"length_mm", std::lround(t.length_m * 1000)}, {"width_mm", std::lround(t.width_m * 1000)},
        {"yaw_deg", std::lround(t.yaw_rad * 180.0 / M_PI)},
        {"n_obs", t.n_obs}, {"n_pts", t.n_pts}, {"range_mm", std::lround(t.range_m * 1000)},
        {"seen_in", t.seen_in}});
    }
    const std::string name = run_id_.empty() ? "no_run_id" : run_id_;
    try {
      fs::create_directories(save_dir_);
      const fs::path tmp = fs::path(save_dir_) / (name + ".json.tmp");
      std::ofstream(tmp) << nlohmann::json{{"run_id", name}, {"frame", map_frame_}, {"unit", "mm"},
        {"saved_unix", std::time(nullptr)}, {"targets", jt}, {"captures", captures_}}.dump(1);
      fs::rename(tmp, fs::path(save_dir_) / (name + ".json"));   // never leave a half-written file
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "save to %s failed: %s", save_dir_.c_str(), e.what());
    }
  }

  void load(const std::string & file)
  {
    try {
      std::ifstream in(file);
      const auto j = nlohmann::json::parse(in);
      run_id_ = j.value("run_id", "");
      captures_ = j.value("captures", nlohmann::json::array());
      for (const auto & e : j.at("targets")) {
        Target t;
        t.id = e.at("id");
        t.status = e.at("status");
        t.x = e.at("x_mm").get<double>() / 1000.0;
        t.y = e.at("y_mm").get<double>() / 1000.0;
        t.height_m = e.at("height_mm").get<double>() / 1000.0;
        t.length_m = e.at("length_mm").get<double>() / 1000.0;
        t.width_m = e.at("width_mm").get<double>() / 1000.0;
        t.yaw_rad = e.value("yaw_deg", 0.0) * M_PI / 180.0;   // older files have no axis
        t.n_obs = e.at("n_obs");
        t.n_pts = e.at("n_pts");
        t.range_m = e.at("range_mm").get<double>() / 1000.0;
        t.seen_in = e.at("seen_in").get<std::vector<std::string>>();
        reg_.restore(t);
      }
      RCLCPP_INFO(get_logger(), "resumed %zu targets of %s from %s", reg_.targets().size(), run_id_.c_str(),
        file.c_str());
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "resume_file %s not loaded: %s", file.c_str(), e.what());
    }
  }

  TrashDetector det_;
  TargetRegistry reg_;
  std::string save_dir_, run_id_;
  nlohmann::json captures_ = nlohmann::json::array();
  std::string map_frame_, base_frame_, camera_frame_, odom_frame_;
  double tf_timeout_s_{0.5}, max_tf_lag_s_{6.0}, target_radius_m_{0.06};
  bool use_frame_tf_{true};
  int unscanned_value_{40};

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::CallbackGroup::SharedPtr sub_group_, srv_group_;
  rclcpp::Publisher<TrashTargets>::SharedPtr det_pub_, targets_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr coverage_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<RgbdFrame>::SharedPtr frame_sub_;
  std::string frame_topic_;
  rclcpp::SubscriptionOptions frame_sub_opts_;
  bool frame_on_demand_{true};
  double frame_idle_s_{4.0};
  std::mutex frame_sub_mutex_;
  std::chrono::steady_clock::time_point last_capture_{};
  std::atomic<int> capturing_{0};
  rclcpp::TimerBase::SharedPtr idle_timer_;
  rclcpp::Service<SearchCapture>::SharedPtr capture_srv_;
  rclcpp::Service<MarkTarget>::SharedPtr mark_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr forget_sub_;

  std::mutex frame_mutex_;
  std::condition_variable frame_cv_;
  RgbdFrame::ConstSharedPtr frame_;
  uint64_t frame_seq_{0};

  std::mutex det_mutex_;
  std::vector<std::pair<Detection, std::string>> held_;   // blobs only the exclusion circles dropped (+ capture label)
  double bin_box_margin_m_{0.03};
  rclcpp::Subscription<TrashTargets>::SharedPtr bin_sub_;
  nav_msgs::msg::MapMetaData map_info_;
  std_msgs::msg::Header map_header_;
  std::vector<char> seen_;
  bool have_map_{false};
  bool scanned_{false};
};

}  // namespace factrio_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<factrio_perception::TrashSearchNode>();
  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 3);
  exec.add_node(node);
  exec.spin();
  rclcpp::shutdown();
  return 0;
}
