#include "factrio_brain_mission/floor_rgb.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace factrio_brain_mission
{
namespace
{

double median_of(std::vector<float> & v)
{
  if (v.empty()) {return 0.0;}
  const size_t m = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<long>(m), v.end());
  return v[m];
}

}  // namespace

std::vector<FloorBlob> detect_floor_blobs(
  const cv::Mat & bgr, const FloorCamera & cam, const FloorParams & prm, nlohmann::json * dbg)
{
  std::vector<FloorBlob> out;
  if (bgr.empty() || cam.fx <= 0 || cam.fy <= 0) {
    if (dbg) {(*dbg)["error"] = "no image or intrinsics";}
    return out;
  }
  const double s = std::min(1.0, static_cast<double>(prm.work_width) / bgr.cols);
  cv::Mat img;
  cv::resize(bgr, img, cv::Size(), s, s, cv::INTER_AREA);
  const int W = img.cols, H = img.rows;

  // 1. 화소 광선 → 바닥 z=0 교차점(줄인 영상 화소마다)
  cv::Mat fx_map(H, W, CV_32FC2, cv::Scalar(NAN, NAN));
  cv::Mat valid(H, W, CV_8U, cv::Scalar(0));
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      const double u0 = (u + 0.5) / s, v0 = (v + 0.5) / s;
      const cv::Vec3d dc((u0 - cam.cx) / cam.fx, (v0 - cam.cy) / cam.fy, 1.0);
      const cv::Vec3d d = cam.R * dc;
      if (d[2] > -1e-6) {continue;}                  // 수평선 위: 바닥과 안 만남
      const double lam = -cam.t[2] / d[2];
      const double x = cam.t[0] + lam * d[0], y = cam.t[1] + lam * d[1];
      if (x < prm.x_min || x > prm.x_max || std::abs(y) > prm.y_abs) {continue;}
      fx_map.at<cv::Vec2f>(v, u) = cv::Vec2f(static_cast<float>(x), static_cast<float>(y));
      valid.at<uchar>(v, u) = 1;
    }
  }
  const int n_valid = cv::countNonZero(valid);
  if (n_valid < 200) {
    if (dbg) {(*dbg)["error"] = "camera sees too little floor"; (*dbg)["floor_px"] = n_valid;}
    return out;
  }

  // 2. 바닥 색(Lab) 중앙값·MAD
  cv::Mat lab;
  cv::cvtColor(img, lab, cv::COLOR_BGR2Lab);
  std::array<std::vector<float>, 3> ch;
  for (int v = 0; v < H; v += 2) {
    for (int u = 0; u < W; u += 2) {
      if (!valid.at<uchar>(v, u)) {continue;}
      const auto p = lab.at<cv::Vec3b>(v, u);
      for (int c = 0; c < 3; ++c) {ch[c].push_back(p[c]);}
    }
  }
  std::array<double, 3> med{}, mad{};
  for (int c = 0; c < 3; ++c) {
    std::vector<float> tmp = ch[c];
    med[c] = median_of(tmp);
    for (auto & x : tmp) {x = std::abs(x - static_cast<float>(med[c]));}
    mad[c] = std::max(2.0, 1.4826 * median_of(tmp));
  }
  cv::Mat mask(H, W, CV_8U, cv::Scalar(0));
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      if (!valid.at<uchar>(v, u)) {continue;}
      const auto p = lab.at<cv::Vec3b>(v, u);
      double z2 = 0, e2 = 0;
      for (int c = 0; c < 3; ++c) {
        const double d = p[c] - med[c];
        z2 += (d / mad[c]) * (d / mad[c]);
        e2 += d * d;
      }
      if (std::sqrt(z2) > prm.color_k && std::sqrt(e2) > prm.color_min) {mask.at<uchar>(v, u) = 255;}
    }
  }
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3}));
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));

  // 3. 덩어리
  cv::Mat labels, stats, cents;
  const int n = cv::connectedComponentsWithStats(mask, labels, stats, cents, 8, CV_32S);
  nlohmann::json blobs = nlohmann::json::array();
  const cv::Vec2d cam_xy(cam.t[0], cam.t[1]);
  for (int k = 1; k < n; ++k) {
    const int area = stats.at<int>(k, cv::CC_STAT_AREA);
    const int bx = stats.at<int>(k, cv::CC_STAT_LEFT), by = stats.at<int>(k, cv::CC_STAT_TOP);
    const int bw = stats.at<int>(k, cv::CC_STAT_WIDTH), bh = stats.at<int>(k, cv::CC_STAT_HEIGHT);
    nlohmann::json bj = {{"area_px", area}, {"bbox", {bx, by, bw, bh}}};
    if (area < prm.min_area_px) {bj["skip"] = "small"; blobs.push_back(bj); continue;}
    // 바닥 접점: 열마다 가장 아래 화소 / 꼭대기: 가장 위 화소
    std::vector<cv::Vec2f> bottom, all;
    int vtop = H, utop = bx + bw / 2;
    for (int u = bx; u < bx + bw; ++u) {
      int vmax = -1;
      for (int v = by; v < by + bh; ++v) {
        if (labels.at<int>(v, u) != k) {continue;}
        vmax = std::max(vmax, v);
        if (v < vtop) {vtop = v; utop = u;}
        const auto f = fx_map.at<cv::Vec2f>(v, u);
        if (std::isfinite(f[0])) {all.push_back(f);}
      }
      if (vmax >= 0) {
        const auto f = fx_map.at<cv::Vec2f>(vmax, u);
        if (std::isfinite(f[0])) {bottom.push_back(f);}
      }
    }
    if (bottom.size() < 3 || all.size() < 10) {bj["skip"] = "no floor contact"; blobs.push_back(bj); continue;}
    std::vector<float> bxs, bys;
    for (auto & f : bottom) {bxs.push_back(f[0]); bys.push_back(f[1]);}
    const double cxm = median_of(bxs), cym = median_of(bys);
    // 높이: 꼭대기 화소 광선에서 카메라로부터 접점까지의 수평 거리만큼 간 점의 높이
    const double u0 = (utop + 0.5) / s, v0 = (vtop + 0.5) / s;
    const cv::Vec3d dt = cam.R * cv::Vec3d((u0 - cam.cx) / cam.fx, (v0 - cam.cy) / cam.fy, 1.0);
    const double rho = std::hypot(cxm - cam_xy[0], cym - cam_xy[1]);
    const double dxy = std::hypot(dt[0], dt[1]);
    const double height = dxy > 1e-6 ? std::max(0.0, cam.t[2] + rho / dxy * dt[2]) : 0.0;
    // 바닥 투영 PCA(낮은 물체일수록 정확)
    double mx = 0, my = 0;
    for (auto & f : all) {mx += f[0]; my += f[1];}
    mx /= all.size();
    my /= all.size();
    double sxx = 0, syy = 0, sxy = 0;
    for (auto & f : all) {sxx += (f[0] - mx) * (f[0] - mx); syy += (f[1] - my) * (f[1] - my); sxy += (f[0] - mx) * (f[1] - my);}
    sxx /= all.size(); syy /= all.size(); sxy /= all.size();
    const double axis = 0.5 * std::atan2(2 * sxy, sxx - syy);
    const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
    const double l1 = tr / 2 + std::sqrt(std::max(0.0, tr * tr / 4 - det)), l2 = std::max(0.0, tr - l1);
    const double length = 4 * std::sqrt(l1), width = 4 * std::sqrt(l2);    // ±2σ
    bj["contact"] = {cxm, cym};
    bj["height"] = height;
    bj["length"] = length;
    bj["width"] = width;
    if (length > prm.max_extent_m && height > 0.30) {bj["skip"] = "too big"; blobs.push_back(bj); continue;}
    if (height > 0.35) {bj["skip"] = "too tall"; blobs.push_back(bj); continue;}
    FloorBlob b;
    const bool lying = height < 0.075;
    if (lying) {
      b.x = mx;
      b.y = my;
    } else {                                           // 앞쪽 바닥 접점에서 시선 방향으로 반지름(3 cm)만큼 안쪽이 중심
      const double ux = (cxm - cam_xy[0]) / std::max(rho, 1e-6), uy = (cym - cam_xy[1]) / std::max(rho, 1e-6);
      b.x = cxm + 0.03 * ux;
      b.y = cym + 0.03 * uy;
    }
    b.height = height;
    b.length = length;
    b.width = width;
    b.axis = axis;
    b.area_px = area;
    b.touches_border = bx <= 0 || by <= 0 || bx + bw >= W || by + bh >= H;
    const int mw = static_cast<int>(bw / s * 1.6), mh = static_cast<int>(bh / s * 1.6);
    const int ucx = static_cast<int>((bx + bw / 2.0) / s), vcy = static_cast<int>((by + bh / 2.0) / s);
    const int rw = std::max(64, mw), rh = std::max(64, mh);
    cv::Rect roi(std::max(0, ucx - rw / 2), std::max(0, vcy - rh / 2), 0, 0);
    roi.width = std::min(rw, bgr.cols - roi.x);
    roi.height = std::min(rh, bgr.rows - roi.y);
    b.roi = roi;
    bj["base"] = {b.x, b.y};
    bj["lying"] = lying;
    blobs.push_back(bj);
    out.push_back(b);
  }
  std::sort(out.begin(), out.end(), [](const FloorBlob & a, const FloorBlob & b) {return a.area_px > b.area_px;});
  if (static_cast<int>(out.size()) > prm.max_blobs) {out.resize(prm.max_blobs);}
  if (dbg) {
    (*dbg)["mode"] = "rgb_floor";
    (*dbg)["floor_px"] = n_valid;
    (*dbg)["floor_lab"] = {med[0], med[1], med[2]};
    (*dbg)["floor_mad"] = {mad[0], mad[1], mad[2]};
    (*dbg)["blobs"] = blobs;
  }
  return out;
}

}  // namespace factrio_brain_mission
