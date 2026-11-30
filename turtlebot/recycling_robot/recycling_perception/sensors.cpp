#include "recycling_perception/sensors.hpp"
#include "recycling_perception/images.hpp"
#include <cv_bridge/cv_bridge.hpp>
#include <numbers>
#include <tf2/LinearMath/Transform.hpp>
namespace recycling {
Sensors::Sensors(rclcpp::Node &n, const Json &c) : node(n), config(c), tf(n.get_clock()), listener(tf) {
  auto qos = rclcpp::SensorDataQoS().keep_last(1);
  listen_image(false);
  listen_image(true);
  listen("scan", scan, qos);
  listen("depth_info", depth_info, qos);
  listen("joints", joints, qos);
  listen("odom", odom, qos);
  listen("map", map, rclcpp::QoS(1).transient_local().reliable());
}
static void frame(const auto &msg, const Json &expected) {
  if (msg.header.frame_id != expected.get<std::string>())
    throw std::runtime_error("unexpected frame " + msg.header.frame_id);
}
void Sensors::listen_image(bool d) {
  auto topic = config.at("topics").at(d ? "depth" : "rgb").get<std::string>();
  if (topic.empty())
    return;
  subscriptions.push_back(node.create_subscription<Image>(
      topic, rclcpp::SensorDataQoS().keep_last(1), [this, d](Image::ConstSharedPtr msg) {
        std::lock_guard lock(mutex);
        received(d ? "depth" : "rgb", msg->header.stamp);
        (d ? depth : rgb) = std::move(msg);
        if (rgb && depth &&
            std::abs((rclcpp::Time(rgb->header.stamp) - rclcpp::Time(depth->header.stamp)).seconds()) <
                .15) {
          paired_rgb = rgb;
          paired_depth = depth;
          arrivals["synchronized RGB"] = arrivals["rgb"];
          arrivals["synchronized depth"] = arrivals["depth"];
        }
      }));
}
std::pair<Image::ConstSharedPtr, Image::ConstSharedPtr> Sensors::pair() {
  Image::ConstSharedPtr color, distance;
  {
    std::lock_guard lock(mutex);
    color = paired_rgb;
    distance = paired_depth;
  }
  return {latest(color, "synchronized RGB"), latest(distance, "synchronized depth")};
}
Json Sensors::view(bool d, Image::ConstSharedPtr msg) {
  if (!msg)
    msg = latest(d ? depth : rgb, d ? "depth" : "rgb");
  frame(*msg, config["frames"][d ? "depth" : "rgb"]);
  if (!msg->width || !msg->height || msg->width > 4096 || msg->height > 2160 ||
      msg->data.size() != size_t(msg->step) * msg->height)
    throw std::runtime_error("invalid image dimensions");
  cv::Mat pixels;
  if (!d)
    pixels = cv_bridge::toCvCopy(msg, "bgr8")->image;
  else if (msg->encoding == "32FC1")
    pixels = cv_bridge::toCvCopy(msg)->image;
  else if (msg->encoding == "16UC1")
    cv_bridge::toCvShare(msg)->image.convertTo(pixels, CV_32F, .001);
  else
    throw std::runtime_error("unsupported depth encoding");
  auto j = encode_view(pixels, d, config);
  j["frame"] = msg->header.frame_id;
  j["stamp_ns"] = rclcpp::Time(msg->header.stamp).nanoseconds();
  return j;
}
Json Sensors::ranges(bool clearance) {
  auto msg = latest(scan, "scan");
  frame(*msg, config["frames"]["scan"]);
  const auto count = msg->ranges.size();
  if (count < 60 || count > 12000 || !std::isfinite(msg->angle_min) ||
      !std::isfinite(msg->angle_increment) || msg->angle_increment <= 0 ||
      std::abs(msg->angle_increment * count - 2 * std::numbers::pi) > .12 ||
      !std::isfinite(msg->range_min) || !std::isfinite(msg->range_max) || msg->range_min < 0 ||
      msg->range_max <= .40)
    throw std::runtime_error("invalid 360 degree scan");
  Json sectors = Json::array();
  // A sector starts at the first beam at or beyond its angular boundary.
  constexpr auto sector_start = [](size_t sector, size_t rays) { return (sector * rays + 35) / 36; };
  static_assert(sector_start(1, 400) == 12 && sector_start(36, 400) == 400 && sector_start(1, 360) == 10);
  for (size_t k = 0; k < 36; ++k) {
    double nearest = msg->range_max;
    size_t valid = 0;
    for (size_t i = sector_start(k, count); i < sector_start(k + 1, count); ++i) {
      auto r = msg->ranges[i];
      if (std::isfinite(r) && r >= msg->range_min && r <= msg->range_max) {
        nearest = std::min(nearest, double(r));
        ++valid;
      } else if (clearance)
        throw std::runtime_error("unknown LiDAR clearance");
    }
    if (clearance && (!valid || nearest < .32))
      throw std::runtime_error("obstacle within local clearance");
    sectors.push_back(valid ? Json(nearest) : Json(nullptr));
  }
  return {{"angle_min_rad", msg->angle_min},
          {"sector_width_rad", msg->angle_increment * count / 36},
          {"min_m", sectors}};
}
Json Sensors::pose() {
  auto m = latest(odom, "odom");
  frame(*m, config["frames"]["odom"]);
  if (m->child_frame_id != config["frames"]["base"].get<std::string>())
    throw std::runtime_error("unexpected odom child");
  auto &p = m->pose.pose;
  auto &q = p.orientation;
  if (!std::isfinite(p.position.x) || !std::isfinite(p.position.y) ||
      !std::isfinite(q.x + q.y + q.z + q.w) ||
      std::abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1) > .01)
    throw std::runtime_error("invalid odometry");
  return {{"x", p.position.x},
          {"y", p.position.y},
          {"yaw", std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))},
          {"frame", m->header.frame_id}};
}
Json Sensors::positions() {
  auto m = latest(joints, "joints");
  if (m->position.size() != m->name.size())
    throw std::runtime_error("invalid joint state");
  Json j = Json::object();
  for (size_t i = 0; i < m->name.size(); ++i) {
    if (!std::isfinite(m->position[i]))
      throw std::runtime_error("non-finite joint state");
    j[m->name[i]] = m->position[i];
  }
  for (auto name : {"joint1", "joint2", "joint3", "joint4", "gripper_left_joint"})
    if (!j.contains(name))
      throw std::runtime_error("incomplete joint states");
  return j;
}
Json Sensors::grid() {
  auto m = latest(map, "map", true);
  frame(*m, config["frames"]["map"]);
  if (!m->info.width || !m->info.height || !(m->info.resolution > 0) ||
      m->data.size() != uint64_t(m->info.width) * m->info.height || m->data.size() > 1048576)
    throw std::runtime_error("invalid or oversized occupancy grid");
  auto &p = m->info.origin;
  return {{"frame", m->header.frame_id},
          {"width", m->info.width},
          {"height", m->info.height},
          {"resolution_m", m->info.resolution},
          {"origin_xy", {p.position.x, p.position.y}},
          {"origin_quaternion", {p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w}},
          {"cells", m->data}};
}
geometry_msgs::msg::TransformStamped Sensors::transform(const std::string &a, const std::string &b) {
  auto t = tf.lookupTransform(a, b, tf2::TimePointZero);
  auto stamp = rclcpp::Time(t.header.stamp, node.get_clock()->get_clock_type());
  if (stamp.nanoseconds() != 0 && std::abs((node.now() - stamp).seconds()) > .8)
    throw std::runtime_error("stale TF");
  return t;
}
Json Sensors::observe() {
  auto [rgb_sample, depth_sample] = pair();
  auto color = view(false, rgb_sample), distance = view(true, depth_sample);
  if (std::abs(color["stamp_ns"].get<int64_t>() - distance["stamp_ns"].get<int64_t>()) > 150000000)
    throw std::runtime_error("RGB-D skew");
  return {{"rgb", color},
          {"depth", distance},
          {"scan", ranges()},
          {"pose", pose()},
          {"joints", positions()}};
}
Json Sensors::alignment(const Json &a) {
  auto [color, d] = pair();
  auto info = latest(depth_info, "depth_info");
  frame(*color, config["frames"]["rgb"]);
  frame(*d, config["frames"]["depth"]);
  frame(*info, config["frames"]["depth"]);
  if (info->width != d->width || info->height != d->height || !d->width || !d->height ||
      !(info->k[0] > 0 && info->k[4] > 0) ||
      !std::isfinite(info->k[0]+info->k[4]+info->k[2]+info->k[5]))
    throw std::runtime_error("invalid depth calibration");
  int u = std::lround(a["u"].get<double>()*(d->width-1)), v = std::lround(a["v"].get<double>()*(d->height-1));
  const auto buffer = cv_bridge::toCvShare(d);
  double depth_m;
  if (d->encoding == "32FC1") depth_m = buffer->image.at<float>(v,u);
  else if (d->encoding == "16UC1") depth_m = .001*buffer->image.at<uint16_t>(v,u);
  else throw std::runtime_error("unsupported metric depth");
  if (!std::isfinite(depth_m) || depth_m <= 0 || depth_m > 5)
    throw std::runtime_error("no valid depth at selected pixel");
  const auto base = config["frames"]["base"].get<std::string>();
  const auto mount = transform(base, d->header.frame_id).transform;
  const auto &q = mount.rotation;
  tf2::Transform tf_base(tf2::Quaternion(q.x,q.y,q.z,q.w),
                         tf2::Vector3(mount.translation.x,mount.translation.y,mount.translation.z));
  const auto p = tf_base * tf2::Vector3((u-info->k[2])*depth_m/info->k[0],
                                         (v-info->k[5])*depth_m/info->k[4],depth_m);
  auto center = p + tf2::Vector3(a["dx"],a["dy"],a["dz"]);
  // Robot remains stationary between motion actions. Look up tip at exposure time to avoid
  // interpreting arm travel as an alignment correction.
  auto tip = tf.lookupTransform(base, config["frames"]["tip"].get<std::string>(),
              rclcpp::Time(d->header.stamp, node.get_clock()->get_clock_type()),
              rclcpp::Duration::from_seconds(.15)).transform.translation;
  auto delta = center - tf2::Vector3(tip.x,tip.y,tip.z);
  auto xyz = [](const tf2::Vector3 &w){return Json::array({w.x(),w.y(),w.z()});};
  return {{"frame",base},{"pixel",{u,v}},{"rgb_stamp_ns",rclcpp::Time(color->header.stamp).nanoseconds()},
          {"depth_stamp_ns",rclcpp::Time(d->header.stamp).nanoseconds()},{"depth_m",depth_m},
          {"surface_m",xyz(p)},{"estimated_center_m",xyz(center)},{"tip_m",{tip.x,tip.y,tip.z}},
          {"correction_m",xyz(delta)},{"error_m",delta.length()}};
}
void Sensors::check_depth_clearance(bool stowed) {
  if (stowed) {
    auto j = positions();
    auto tip = transform(config["frames"]["base"], config["frames"]["tip"]).transform.translation;
    if (std::abs(j["joint1"].get<double>()) > .13 || std::abs(j["joint2"].get<double>()+1) > .13 ||
        std::abs(j["joint3"].get<double>()-.7) > .13 || std::abs(j["joint4"].get<double>()-.3) > .13 ||
        tip.x > .125 || tip.z < .24)
      throw std::runtime_error("precision approach requires measured folded arm; reset_arm first");
  }
  auto img = latest(depth, "depth");
  auto info = latest(depth_info, "depth_info");
  frame(*info, config["frames"]["depth"]);
  if (info->width != img->width || info->height != img->height ||
      !std::isfinite(info->k[0] + info->k[4] + info->k[2] + info->k[5]) || info->k[0] <= 0 ||
      info->k[4] <= 0)
    throw std::runtime_error("invalid depth calibration");
  if (img->encoding != "16UC1" && img->encoding != "32FC1")
    throw std::runtime_error("invalid depth encoding");
  auto shared = cv_bridge::toCvShare(img);
  auto &pixels = shared->image;
  const auto tf_msg = transform(config["frames"]["base"], img->header.frame_id).transform;
  const auto &q = tf_msg.rotation;
  tf2::Transform to_base(tf2::Quaternion(q.x, q.y, q.z, q.w),
                         tf2::Vector3(tf_msg.translation.x, tf_msg.translation.y, tf_msg.translation.z));
  int valid = 0, total = 0;
  const int stride = stowed ? 1 : 4;
  for (int v = 0; v < pixels.rows; v += stride)
    for (int u = 0; u < pixels.cols; u += stride) {
      const double d =
          img->encoding == "16UC1" ? pixels.at<uint16_t>(v, u) * .001 : pixels.at<float>(v, u);
      ++total;
      if (!std::isfinite(d) || d <= 0 || d > 8)
        continue;
      ++valid;
      if (d > .45)
        continue;
      auto point = to_base *
                   tf2::Vector3((u - info->k[2]) * d / info->k[0], (v - info->k[5]) * d / info->k[4], d);
      if (point.x() > (stowed ? 0. : .12) && point.x() < (stowed ? .20 : .27) &&
          std::abs(point.y()) < .18 && point.z() > (stowed ? .008 : .015) &&
          point.z() < .36)
        throw std::runtime_error("obstacle in near-field depth image");
    }
  if (valid < std::max(1, total / 8))
    throw std::runtime_error("insufficient valid depth");
}
void Sensors::safe() {
  auto [color, d] = pair();
  frame(*color, config["frames"]["rgb"]);
  frame(*d, config["frames"]["depth"]);
  if (!color->width || !d->width || d->data.empty() || color->data.empty())
    throw std::runtime_error("missing camera pixels");
  if (std::abs((rclcpp::Time(color->header.stamp) - rclcpp::Time(d->header.stamp)).seconds()) > .15)
    throw std::runtime_error("camera skew");
  ranges(true);
  pose();
  positions();
}
} // namespace recycling
