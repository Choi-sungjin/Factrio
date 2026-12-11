// 깊이 없이 RGB 한 장으로 바닥 위 물체 덩어리를 찾는다(RealSense 깊이 장애 대비 폴백).
//   1. 카메라 내부값 + TF(카메라 → base_footprint)로 화소마다 광선을 만들고 바닥 평면 z=0과 만나는 점을 구한다.
//   2. 바닥으로 보이는 화소들의 Lab 색 중앙값·MAD로 바닥 색을 잡고, 많이 다른 화소를 물체로 본다.
//   3. 덩어리마다 가장 아래 화소(바닥 접점)의 광선 교차로 위치를, 가장 위 화소 광선으로 높이를, 바닥 투영 PCA로 긴 축을 어림한다.
// 종류 판별은 하지 않는다(노드가 잘라 낸 영상을 PC /v1/classify에 묻는다).
#pragma once

#include <array>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace factrio_brain_mission
{

struct FloorCamera
{
  double fx{0}, fy{0}, cx{0}, cy{0};   // 원본 영상 화소 기준
  cv::Matx33d R;                        // 카메라 광학 좌표 → base_footprint 회전
  cv::Vec3d t;                          // 카메라 원점의 base_footprint 위치(m)
};

struct FloorParams
{
  int work_width{320};          // 계산용으로 줄인 폭(px)
  double x_min{0.17}, x_max{1.6}, y_abs{1.0};   // 바닥으로 볼 범위(base_footprint, m). 0.17 m 안쪽은 차체 앞 모서리·팔
  double color_k{3.5};          // 바닥 색에서 MAD 몇 배 벗어나면 물체
  double color_min{14.0};       // 그래도 Lab 거리 이만큼은 달라야 물체
  int min_area_px{50};          // 줄인 영상 기준 최소 넓이
  double max_extent_m{0.30};    // 바닥 투영 긴 쪽이 이보다 크면 쓰레기가 아님(벽·가구)
  int max_blobs{4};
};

struct FloorBlob
{
  double x{0}, y{0};            // 물체 중심 바닥 위치(base_footprint)
  double height{0};             // 어림 높이(m)
  double length{0}, width{0};   // 바닥 투영 크기(m)
  double axis{0};               // 긴 축 방향(base_footprint, rad)
  bool touches_border{false};
  int area_px{0};
  cv::Rect roi;                 // 원본 영상 기준 잘라 낼 영역(여유 포함)
};

std::vector<FloorBlob> detect_floor_blobs(
  const cv::Mat & bgr, const FloorCamera & cam, const FloorParams & prm, nlohmann::json * dbg = nullptr);

}  // namespace factrio_brain_mission
