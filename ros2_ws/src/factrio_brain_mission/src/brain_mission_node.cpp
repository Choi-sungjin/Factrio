// 두뇌 미션 노드(brain_mission_node): PA18 실물에서 두뇌 v5(PC 로컬 Qwen, learning/brain/brain_server.py)가
// 기술을 하나씩 고르면 수행하고, 결과를 보고 다시 묻는다(Isaac 경기장 arena_chat과 같은 닫힌 고리). 클라우드 API 없음.
//
//   /brain/instruction (std_msgs/String) 한국어 명령 → 두뇌 /v1/turn ↔ 기술 수행 … → /brain/reply(답·보고)
//   기술(1단계): survey·look_around(제자리 돌며 깊이로 바닥 물체 찾기 → PC SmolVLM2로 종류 판별),
//                scan_bins(차체 Pi 카메라 AprilTag 30·31·32), find(물체 앞으로), goto(시작·가운데·수거함 앞), wait
//                sort·pick·place는 2단계(지금은 "준비 안 됨"으로 두뇌에 알림)
//   주행: /scan 라이다를 오도메트리 격자(4 cm, 본 장애물 memory_s초 기억)에 쌓고 차체 반경만큼 부풀려 A* →
//         경로를 따라가다 앞이 막히면 미리 멈추고 다시 계획, 길이 없으면 장애물이 사라질 때까지 기다렸다가 다시 확인
//   연속 분리수거(두뇌 action continuous=true): 제자리 8방향 탐색 → 못 찾으면 코스트맵 순찰 경유점으로 A* 이동하며 탐색 →
//         수거함 태그가 없으면 scan_bins → (로봇→물체 + 물체→수거함) 거리 최소 순으로 집기(2번 연속 실패하면 손목 카메라로
//         다시 찾기, 최대 max_pick_attempts번; arm_mode=ik 기본, smolvla면 /vla/start) → 맞는 태그 수거함에 넣기 → 반복(멈춰까지)
//   bag 기록(두뇌 action record_bag=true 또는 record_bag 매개변수): ros2 bag record 자식 프로세스, 끝·취소 때 SIGINT로 마감
//   집기 RAG: 시도·성공·투입마다 rag_dir/grasp_rag_index.jsonl + grasp_rag.db(SQLite FTS5·특징 벡터), PC 두뇌 /v1/rag/ingest
//   깊이 장애 폴백: /rgbd/frame(깊이)이 없거나 비면 손목 RGB(또는 차체 카메라) + TF로 바닥 z=0 광선 교차 → /v1/classify
//   dry_run(기본 true): /cmd_vel·팔·/vla/start 명령을 내지 않고 경로·인식·기록만 계산
//   멈춤: /brain/instruction에 "멈춰·정지·그만" 또는 /brain_mission/cancel

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <functional>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <execinfo.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/version.hpp>
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#include <opencv2/objdetect/aruco_detector.hpp>       // PA18(OpenCV 4.10)
#define FACTRIO_ARUCO_DETECTOR 1
#else
#include <opencv2/aruco.hpp>                          // PC(OpenCV 4.6 + contrib)
#define FACTRIO_ARUCO_DETECTOR 0
#endif
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_brain_mission/arm_ik.hpp"
#include "factrio_brain_mission/arm_safety.hpp"
#include "factrio_brain_mission/bag_recorder.hpp"
#include "factrio_brain_mission/floor_rgb.hpp"
#include "factrio_brain_mission/grasp_rag.hpp"
#include "factrio_brain_mission/http_client.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_interfaces/msg/run_event.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "rclcpp_action/rclcpp_action.hpp"

using namespace std::chrono_literals;
using nlohmann::json;

namespace
{
double wrap(double a) {return std::atan2(std::sin(a), std::cos(a));}

// ROS 바이트 배열 → OpenCV 디코드
template<class V>
cv::Mat decode(V & data, int flags)
{
  if (data.empty()) {return cv::Mat();}
  return cv::imdecode(cv::Mat(1, static_cast<int>(data.size()), CV_8UC1, data.data()), flags);
}

std::string b64(const std::vector<uchar> & in) {return factrio_http::base64(in);}
std::vector<uchar> b64_decode(const std::string & in)
{
  static const std::string kT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::array<int, 256> lut;
  lut.fill(-1);
  for (int i = 0; i < 64; ++i) {lut[static_cast<unsigned char>(kT[i])] = i;}
  std::vector<uchar> out;
  out.reserve(in.size() * 3 / 4);
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (lut[c] == -1) {continue;}
    val = (val << 6) + lut[c];
    valb += 6;
    if (valb >= 0) {out.push_back(static_cast<uchar>((val >> valb) & 0xFF)); valb -= 8;}
  }
  return out;
}

// sensor_msgs/Image(rgb8·bgr8·mono8) → BGR
cv::Mat to_bgr(const sensor_msgs::msg::Image & m)
{
  if (m.data.empty()) {return cv::Mat();}
  auto * d = const_cast<uint8_t *>(m.data.data());
  cv::Mat out;
  if (m.encoding == "rgb8" || m.encoding == "bgr8") {
    cv::Mat a(static_cast<int>(m.height), static_cast<int>(m.width), CV_8UC3, d, m.step);
    if (m.encoding == "rgb8") {cv::cvtColor(a, out, cv::COLOR_RGB2BGR);} else {out = a.clone();}
  } else if (m.encoding == "mono8") {
    cv::Mat a(static_cast<int>(m.height), static_cast<int>(m.width), CV_8UC1, d, m.step);
    cv::cvtColor(a, out, cv::COLOR_GRAY2BGR);
  }
  return out;
}

std::string expand_home(const std::string & p)
{
  if (p.rfind("~/", 0) == 0) {
    const char * h = std::getenv("HOME");
    return std::string(h ? h : "") + p.substr(1);
  }
  return p;
}

std::string iso_now()
{
  char b[40];
  const std::time_t t = std::time(nullptr);
  std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return b;
}

std::string stamp_now()
{
  char b[32];
  const std::time_t t = std::time(nullptr);
  std::strftime(b, sizeof(b), "%Y%m%d_%H%M%S", std::localtime(&t));
  return b;
}

std::string kind_task(const std::string & k)
{
  return k == "bottle" ? "pick up the plastic bottle" : k == "carton" ? "pick up the paper carton" : "pick up the can";
}

struct Item
{
  int id{0};               // 미션 안 물체 번호(RAG 에피소드 id에 씀)
  std::string kind;
  double x{0}, y{0};      // odom
  bool lying{false};
  double height{0};
  double axis{0};          // 누운 물체의 긴 축 방향(오도메트리 rad)
  std::string state{"floor"};
  std::string result;      // 분리수거 결과(correct·pick_failed·…)
  int tag{0};
  bool injected{false};    // dry_run 시험용으로 넣은 물체
};

// 파노라마 스캔 후보: 판정 전 깊이 덩어리(위치·잘라 낸 영상·화면 가운데에서 떨어진 정도)
struct PanoCand
{
  Item it;                    // 위치·높이·축(종류는 판정 뒤에 채운다)
  std::vector<uchar> jpg;     // 잘라 낸 컬러 영상
  double center_off{1.0};     // 덩어리 중심이 화면 가운데에서 떨어진 비율(0 가운데 ~ 1 가장자리)
  int view{-1};
  cv::Rect roi;
};

struct Pose {double x{0}, y{0}, yaw{0};};

constexpr double kRes = 0.04;     // 격자 4 cm
constexpr int kN = 200;           // 8 m × 8 m, 원점(오도메트리 0,0) 가운데
}  // namespace

class BrainMission : public rclcpp::Node
{
public:
  BrainMission()
  : Node("brain_mission_node"), tf_buf_(get_clock()), tf_lis_(tf_buf_)
  {
    mclk_ = get_parameter("use_sim_time").as_bool() ? get_clock() : std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
    url_ = declare_parameter<std::string>("brain_url", "");
    if (url_.empty()) {
      const char * v = std::getenv("FACTRIO_BRAIN_URL");
      url_ = (v && *v) ? v : "http://localhost:47620";
    }
    dry_run_ = declare_parameter<bool>("dry_run", true);
    memory_s_ = declare_parameter<double>("memory_s", 20.0);
    free_memory_s_ = declare_parameter<double>("free_memory_s", 600.0);   // 라이다 광선이 지나간 "본 빈 칸" 기억(초)
    inflate_m_ = declare_parameter<double>("inflate_m", 0.20);
    // 주행 백엔드: astar(노드 안 라이다 격자 A*, 기본) | nav2(NavigateToPose 액션, factrio_navigation bringup 필요)
    nav_backend_ = declare_parameter<std::string>("nav_backend", "astar");
    nav2_action_ = declare_parameter<std::string>("nav2_action", "navigate_to_pose");
    nav2_timeout_s_ = declare_parameter<double>("nav2_timeout_s", 120.0);
    nav2_lk_tol_ = declare_parameter<double>("nav2_lk_tol_rad", 0.15);   // Nav2 이동 전 팔이 lk(스캔용 정면 보기) 자세인지
    // Nav2가 멈추거나 실패했을 때 목표까지 이 거리 안이면 미션 A* 주행기가 이어받는다(0이면 넘겨받지 않음)
    nav2_handoff_m_ = declare_parameter<double>("nav2_handoff_m", 3.0);
    nav2_stall_s_ = declare_parameter<double>("nav2_stall_s", 15.0);       // 이 시간 동안 2 cm도 못 다가가면 Nav2를 끊음
    // 바퀴 명령 토픽. 비우면 백엔드로 정한다: astar → /cmd_vel(diff_drive 직접), nav2 → /cmd_vel_mission(twist_mux 입력).
    // nav2인데 /cmd_vel을 주면 collision_monitor와 둘이 바퀴에 쓰게 되어(안전층 우회) 거부하고 /cmd_vel_mission으로 바꾼다.
    cmd_vel_topic_ = declare_parameter<std::string>("cmd_vel_topic", "");
    if (cmd_vel_topic_.empty()) {cmd_vel_topic_ = nav_backend_ == "nav2" ? "/cmd_vel_mission" : "/cmd_vel";}
    if (nav_backend_ == "nav2" && cmd_vel_topic_ == "/cmd_vel") {
      RCLCPP_ERROR(get_logger(), "nav_backend nav2 with cmd_vel_topic /cmd_vel would bypass twist_mux and collision_monitor; "
        "using /cmd_vel_mission instead");
      cmd_vel_topic_ = "/cmd_vel_mission";
    }
    // A* 라이다 격자 입력. 비우면 nav2 → /scan_filtered(자기 몸 필터 뒤, 팔·든 물체가 장애물로 안 찍힘), astar → /scan
    scan_topic_ = declare_parameter<std::string>("scan_topic", "");
    if (scan_topic_.empty()) {scan_topic_ = nav_backend_ == "nav2" ? "/scan_filtered" : "/scan";}
    // 길이 없으면 낮은 물체(가상 장애물: 라이다에 안 잡히는 쓰레기)를 빼고 다시 계획해 밀고 지나간다
    push_low_objects_ = declare_parameter<bool>("push_low_objects", true);
    // 가상 장애물을 Nav2 코스트맵용 점구름으로도 낼지(기본 끔: 집기 대상은 장애물이 아니라 집을 대상)
    publish_virtual_ = declare_parameter<bool>("publish_virtual_obstacles", false);
    vmax_ = declare_parameter<double>("max_linear", 0.08);
    wmax_ = declare_parameter<double>("max_angular", 0.6);
    stop_m_ = declare_parameter<double>("stop_margin_m", 0.12);
    nav_stuck_s_ = declare_parameter<double>("nav_stuck_s", 4.0);
    declare_parameter<bool>("allow_test_inject", false);
    // 사전 자세 0.40 m: 앞면 → 수거함 옆판 약 0.18 m(A* 앞 멈춤 여유 0.12 m보다 넓게). 0.35 m면 옆판에 막혀 멈춤·재계획을
    // 121번 되풀이했다(트윈). 캔 수거함 정면 0.40 m 자리는 칸막이 끝까지 0.18 m라 여유 기준도 0.17 m
    bin_clear_m_ = declare_parameter<double>("bin_clear_m", 0.17);
    bin_reread_m_ = declare_parameter<double>("bin_reread_m", 1.2);     // 태그를 다시 읽는 거리(수거함 중심에서)
    declare_parameter<double>("grasp_z_offset_m", 0.010);
    declare_parameter<double>("grasp_fwd_offset_m", 0.010);   // 12-08 실물 조건 시뮬 결과   // 12-08 실물: 깊이 중심이 가까운 쪽으로 치우쳐 0.228은 빈손, 0.248은 잡음 → 팔 방향으로 더 뻗는다
    declare_parameter<bool>("front_straight", true);
    declare_parameter<bool>("hold_vis", true);           // 들고 나서 dr 높이에서 손목 카메라로 쥠 판정
    declare_parameter<double>("hold_vis_frac", 0.12);    // 아래쪽 55% 물체 색 비율 기준. 12-08 실물: 빈손 0.074, 쥠 0.172의 가운데
    declare_parameter<int>("obj_sat_min", 60);       // 컬러 물체 마스크: 채도(0~255) 이상이면 물체(회색 카펫 제외)
    declare_parameter<int>("obj_white_v_min", 215);  // 또는 아주 밝으면(흰 종이) 물체
    grasp_lying_frac_ = declare_parameter<double>("grasp_lying_frac", 0.62);   // 누운 물체 집는 높이(바닥 위 높이의 비율)      // 수거함 사전 자세가 지도상 벽에서 떨어져야 할 거리
    // 판정이 can인데 누워 있고 깊이로 잰 길이(주축 4σ)가 이보다 길면 누운 페트병으로 본다
    // (트윈: 페트병을 can으로 판정해 4번 집다 놓침. 다 보이면 4σ ≈ 1.15 L → 캔 13.3 cm ≈ 0.15, 페트병 17 cm ≈ 0.20)
    can_max_len_m_ = declare_parameter<double>("can_max_len_m", 0.17);
    bbox_max_shift_m_ = declare_parameter<double>("bbox_max_shift_m", 0.12);   // VLM bbox로 옮길 수 있는 최대 거리(넘으면 원래 위치)
    bin_spacing_m_ = declare_parameter<double>("bin_spacing_m", 0.486);
    tag_range_scale_ = declare_parameter<double>("tag_range_scale", 0.965);   // 태그 거리 보정(트윈 측정)
    grip_empty_m_ = declare_parameter<double>("grip_empty_m", 0.003);         // 이보다 닫혔으면 빈손   // 수거함 사이 간격(경기장 배치)
    {
      // 수거함을 마주 봤을 때 왼쪽→오른쪽 태그 순서(경기장: 종이팩 32, 페트 31, 캔 30)
      std::stringstream ss(declare_parameter<std::string>("bin_order", "32,31,30"));
      std::string t;
      while (std::getline(ss, t, ',')) {if (!t.empty()) {bin_order_.push_back(std::stoi(t));}}
    }     // 명령 중 이만큼(미션 시계) 안 움직이면 끼임으로 보고 포기      // 차체 앞 모서리에서 이만큼 안에 장애물이면 미리 멈춤
    wait_s_ = declare_parameter<double>("wait_s", 150.0);
    tag_m_ = declare_parameter<double>("tag_size_m", 0.048);
    max_turns_ = declare_parameter<int>("max_turns", 8);
    grasp_x_ = declare_parameter<double>("grasp_x_m", 0.22);          // 집을 때 물체 중심의 base_link x
    approach_m_ = declare_parameter<double>("approach_m", 0.30);       // 집기 전 멈추는 거리(물체 중심에서)
    grip_open_ = declare_parameter<double>("gripper_open_m", 0.019);
    grip_closed_ = declare_parameter<double>("gripper_closed_m", -0.0084);
    hold_margin_ = declare_parameter<double>("holding_margin_m", 0.003); // 닫힌 값보다 이만큼 더 열려 있으면 쥔 것
    // 놓는 점: 사전 자세(수거함 중심 앞 0.40 m)에서 0.12 m 다가간 뒤 앞 0.26 m → 수거함 중심 근처.
    // 누운 캔(13.3 cm)은 팔 방향으로 쥐어져 수거함 안쪽 깊이 19 cm에 앞뒤 3 cm 남짓 여유뿐이다(0.24: 앞 턱, 0.30: 뒷벽에 걸림)
    place_x_ = declare_parameter<double>("place_x_m", 0.26);
    place_z_ = declare_parameter<double>("place_z_m", 0.24);
    bin_gap_m_ = declare_parameter<double>("bin_gap_m", 0.05);
    bin_front_m_ = declare_parameter<double>("bin_front_m", 0.40);     // 수거함 정면 어프로치: 수거함 중심 앞 사전 자세 거리
    bin_lat_tol_m_ = declare_parameter<double>("bin_lat_tol_m", 0.03);  // 수거함 축에서 옆으로 벗어나도 되는 거리        // 넣기 전 차체 앞 모서리와 수거함 사이
    enable_rag_throw_ = declare_parameter<bool>("enable_rag_throw", true);  // 인플레이션 막힘 시 토크 기반 RAG 오버헤드 투척 활성화
    arm_vel_ = declare_parameter<double>("arm_max_vel_rad_s", 0.5);
    arm_profile_ = declare_parameter<std::string>("arm_profile", "quintic");   // linear(이전) | quintic | quintic_fast
    arm_fast_vel_ = declare_parameter<double>("arm_fast_vel_rad_s", 0.8);
    arm_acc_ = declare_parameter<double>("arm_max_acc_rad_s2", 1.0);
    settle_tol_ = declare_parameter<double>("arm_settle_tol_rad", 0.087);   // 5 deg
    cam_box_check_ = declare_parameter<bool>("cam_box_check", true);   // false: 앞 카메라 마운트 금지 상자 검사 끔(URDF로 따로 확인했을 때만)
    grip_close_s_ = declare_parameter<double>("gripper_close_s", 1.5);          // 끝까지 닫는 데 쓰는 시간(천천히)
    // 집기 동작 시간·자세: 시뮬 종이팩 집기 300회 탐색(2026-12-07, sim/grasp_opt) 결과. 기준(1.5 s x3, 후퇴 0.07)
    // 6.04 s 95% → 2.54 s 98%. 집기 구간만 목표 시간으로 움직이고, 속도·가속도는 아래 상한 안에서만 줄인다.
    grasp_pre_s_ = declare_parameter<double>("grasp_pre_s", 0.51);            // 측정 자세 → 사전 집기 자세
    grasp_desc_s_ = declare_parameter<double>("grasp_desc_s", 0.65);          // 사전 집기 자세 → 집기 자세
    grasp_lift_s_ = declare_parameter<double>("grasp_lift_s", 0.56);          // 집기 자세 → 사전 집기 자세(들기)
    grasp_vel_cap_ = declare_parameter<double>("grasp_max_vel_rad_s", 3.0);   // 집기 구간 관절 속도 상한
    grasp_acc_cap_ = declare_parameter<double>("grasp_max_acc_rad_s2", 12.0); // 집기 구간 관절 가속도 상한
    grasp_back_m_ = declare_parameter<double>("grasp_back_m", 0.057);         // 사전 집기 자세: 손 방향으로 물러난 거리
    grasp_pitch_lying_ = declare_parameter<double>("grasp_pitch_lying", 0.95); // 누운 물체 손 기울기 첫 후보(12-08 실물: 수직 1.30은 빈손, 0.90은 잡음. 시뮬 최적 1.41)
    grasp_pitch_stand_ = declare_parameter<double>("grasp_pitch_stand", 0.63); // 선 물체 손 기울기 첫 후보
    grasp_stand_frac_ = declare_parameter<double>("grasp_stand_frac", 0.53);  // 선 물체 집는 높이(높이 비율)
    grip_contact_lag_ = declare_parameter<double>("gripper_contact_lag_m", 0.003); // 명령보다 이만큼 뒤처진 채 멈추면 접촉
    grip_squeeze_ = declare_parameter<double>("gripper_squeeze_m", 0.0015);     // 접촉 뒤 더 조이는 양
    // 연속 분리수거·집기 재시도
    max_pick_attempts_ = declare_parameter<int>("max_pick_attempts", 10);
    rescan_after_ = declare_parameter<int>("rescan_after_failures", 2);
    arm_mode_ = declare_parameter<std::string>("arm_mode", "ik");                  // ik | smolvla(/vla/start)
    vla_timeout_s_ = declare_parameter<double>("vla_timeout_s", 120.0);
    continuous_max_cycles_ = declare_parameter<int>("continuous_max_cycles", 0);   // 0이면 멈춰까지
    idle_wait_s_ = declare_parameter<double>("idle_wait_s", 10.0);
    patrol_radii_ = declare_parameter<std::vector<double>>("patrol_radii_m", {0.8, 1.6});
    patrol_n_ = declare_parameter<int>("patrol_directions", 8);
    // 깊이 장애 폴백
    rgb_fallback_ = declare_parameter<bool>("rgb_fallback", true);
    // 찾기 방식: panorama(바퀴는 세우고 모터 11 joint1 +180° → −180° 파노라마, 판정은 다 돈 뒤 후보마다 한 번) | rotate(예전: 바퀴로 45°씩)
    survey_mode_ = declare_parameter<std::string>("survey_mode", "panorama");
    pano_j1_max_deg_ = declare_parameter<double>("pano_j1_max_deg", 180.0);   // joint1 한계 ±π 바로 안쪽으로 잘린다
    pano_step_deg_ = declare_parameter<double>("pano_step_deg", 30.0);
    pano_far_pose_ = declare_parameter<std::vector<double>>("pano_far_pose", std::vector<double>{});
    pano_min_depth_m_ = declare_parameter<double>("pano_min_depth_m", 0.20);
    look_pose_ = declare_parameter<std::vector<double>>("look_pose", std::vector<double>{});   // 측정 자세 [j2, j3, j4], 비우면 lk   // 카메라에서 이보다 가까운 깊이는 버린다(손가락·자기 몸)
    finger_mask_v0_ = declare_parameter<double>("finger_mask_v0", 0.62);       // 손가락 가림: 화면 아래쪽 시작(높이 비율)
    finger_mask_u0_ = declare_parameter<double>("finger_mask_u0", 0.15);       // 왼쪽(폭 비율)
    finger_mask_u1_ = declare_parameter<double>("finger_mask_u1", 0.65);       // 오른쪽(폭 비율)    // [j2, j3, j4], 비우면 [-1.0, 0.7, 0.3]
    pano_near_pose_ = declare_parameter<std::vector<double>>("pano_near_pose", std::vector<double>{});  // 비우면 lk        // D435 컬러 수평 화각 약 69° → 겹침 39°
    pano_settle_ms_ = declare_parameter<int>("pano_settle_ms", 400);
    pano_merge_m_ = declare_parameter<double>("pano_merge_m", 0.10);          // 여러 장에 찍힌 같은 물체로 볼 거리
    // 분리수거 집기 어프로치: astar_side(집기 시험과 같은 A* 장축 옆 어프로치 + 옆 집기) | front(예전: 장축 끝 → 정면 집기)
    sort_approach_ = declare_parameter<std::string>("sort_approach", "astar_side");
    // 찾기(search_area): 파노라마 → 먼 후보에 다가가 다시 판정 → 지도 기반 순찰 지점마다 파노라마
    judge_max_m_ = declare_parameter<double>("judge_max_m", 0.8);             // 이보다 먼 후보는 판정하지 않고 다가갈 후보로
    rejudge_standoff_m_ = declare_parameter<double>("rejudge_standoff_m", 0.5); // 다가가 다시 볼 거리
    cover_radius_m_ = declare_parameter<double>("cover_radius_m", 0.6);       // 순찰 지점에서 판정 가능한 거리(바닥 덮기 반경)
    cover_clear_m_ = declare_parameter<double>("cover_clear_m", 0.30);        // 순찰 지점이 벽·장애물에서 떨어질 거리
    cover_max_points_ = declare_parameter<int>("cover_max_points", 12);
    drive_detect_s_ = declare_parameter<double>("drive_detect_s", 1.0);       // Nav2 주행 중 손목 카메라로 바닥 물체 찾는 주기(0이면 끔)
    patrol_far_only_ = declare_parameter<bool>("patrol_far_only", true);      // 순찰 지점 파노라마는 먼 단만(가까운 곳은 주행 중에 본다)
    // RGB 바닥 덩어리(detect_floor_blobs)가 이 횟수 연속 비면 현재 자세에 물체 없음 → 대기 없이 다음 탐색/제자리 회전
    floor_empty_frames_ = declare_parameter<int>("floor_empty_frames", 3);
    force_rgb_ = declare_parameter<bool>("force_rgb", false);
    use_depth_pro2_ = declare_parameter<bool>("use_depth_pro2", true);
    rgb_source_ = declare_parameter<std::string>("rgb_source", "auto");            // auto | wrist | body
    floor_frame_ = declare_parameter<std::string>("floor_frame", "base_footprint");
    // bag 기록
    record_bag_param_ = declare_parameter<bool>("record_bag", false);
    bag_dir_ = expand_home(declare_parameter<std::string>("bag_dir", "~/brain_bags"));
    bag_storage_ = declare_parameter<std::string>("bag_storage", "mcap");
    bag_preset_ = declare_parameter<std::string>("bag_preset", "zstd_fast");
    bag_topics_ = declare_parameter<std::vector<std::string>>("bag_topics", {
      "/brain_mission/wrist/compressed", "/body_cam/image_raw/compressed", "/body_cam/camera_info",
      "/camera/color/camera_info", "/rgbd/frame", "/scan", "/odom", "/joint_states", "/tf", "/tf_static", "/cmd_vel",
      "/arm_controller/joint_trajectory", "/gripper_controller/joint_trajectory", "/brain_mission/events",
      "/brain_mission/state", "/brain/instruction", "/brain/reply", "/vla/status"});
    bag_raw_color_ = declare_parameter<bool>("bag_raw_color", false);              // 원본 손목 영상(약 27 MB/s)도 기록
    bag_image_hz_ = declare_parameter<double>("bag_image_hz", 3.0);                // 기록용 손목 JPEG(/brain_mission/wrist/compressed)
    bag_min_free_gb_ = declare_parameter<double>("bag_min_free_gb", 1.0);
    bag_max_s_ = declare_parameter<double>("bag_max_s", 1800.0);
    // 집기 RAG
    rag_dir_ = expand_home(declare_parameter<std::string>("rag_dir", "~/brain_rag"));
    rag_ingest_ = declare_parameter<bool>("rag_ingest", true);                    // PC 두뇌 /v1/rag/ingest에도 보냄
    test_fail_attempts_ = declare_parameter<int>("test_fail_attempts", 0);         // dry_run 시험: 물체마다 처음 n번 집기 실패로
    {
      std::string err;
      if (!rag_.open(rag_dir_, &err)) {RCLCPP_WARN(get_logger(), "grasp RAG store %s: %s", rag_dir_.c_str(), err.c_str());}
    }
    {
      factrio_brain_mission::ArmGeometry g;                           // PA18 관절 한계(arm_positions.xacro, 손목 카메라 브래킷 −1.30)
      g.limits = {{{-3.1415, 3.14}, {-2.0755, 1.8545}, {-2.0417, 1.5708}, {-1.30, 2.1813}}};
      ik_ = factrio_brain_mission::ArmIk(g);
    }
    hit_t_.assign(kN * kN, -1e9);
    free_t_.assign(kN * kN, -1e9);

    auto sq = rclcpp::SensorDataQoS();
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(scan_topic_, sq,
        [this](sensor_msgs::msg::LaserScan::SharedPtr m) {on_scan(m);});
    // SLAM 지도(순찰 지점 고르기용). slam_toolbox가 transient_local로 낸다
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>("/map", rclcpp::QoS(1).transient_local().reliable(),
        [this](nav_msgs::msg::OccupancyGrid::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); map_ = m;});
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>("/odom", 20,
        [this](nav_msgs::msg::Odometry::SharedPtr m) {
          tf2::Quaternion q(m->pose.pose.orientation.x, m->pose.pose.orientation.y, m->pose.pose.orientation.z,
          m->pose.pose.orientation.w);
          double r, p, y;
          tf2::Matrix3x3(q).getRPY(r, p, y);
          std::lock_guard<std::mutex> l(mu_);
          pose_ = {m->pose.pose.position.x, m->pose.pose.position.y, y};
          have_odom_ = true;
          odom_t_ = mnow();
        });
    rgbd_sub_ = create_subscription<factrio_interfaces::msg::RgbdFrame>("/rgbd/frame", sq,
        [this](factrio_interfaces::msg::RgbdFrame::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); rgbd_ = m; rgbd_t_ = now_s();});
    body_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>("/body_cam/image_raw/compressed", sq,
        [this](sensor_msgs::msg::CompressedImage::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); body_ = m; body_t_ = now_s();});
    binfo_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>("/body_cam/camera_info", sq,
        [this](sensor_msgs::msg::CameraInfo::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); binfo_ = m;});
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>("/joint_states", sq,
        [this](sensor_msgs::msg::JointState::SharedPtr m) {
          std::lock_guard<std::mutex> l(mu_);
          for (size_t k = 0; k < m->name.size() && k < m->position.size(); ++k) {
            const auto & n = m->name[k];
            if (n.size() == 6 && n.rfind("joint", 0) == 0 && n[5] >= '1' && n[5] <= '4') {
              const int j = n[5] - '1';
              q_[j] = m->position[k];
              if (k < m->velocity.size()) {qd_[j] = m->velocity[k];}
              if (k < m->effort.size()) {eff_[j] = m->effort[k];}
              have_q_ = true;
            }
            if (n == "gripper_left_joint") {
              grip_q_ = m->position[k];
              if (k < m->effort.size()) {grip_eff_ = m->effort[k];}
            }
          }
        });
    color_sub_ = create_subscription<sensor_msgs::msg::Image>("/camera/color/image_raw", sq,
        [this](sensor_msgs::msg::Image::SharedPtr m) {on_color(m);});
    cinfo_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", sq,
        [this](sensor_msgs::msg::CameraInfo::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); cinfo_ = m;});
    vla_status_sub_ = create_subscription<std_msgs::msg::String>("/vla/status", 10,
        [this](std_msgs::msg::String::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); vla_status_ = m->data; vla_status_t_ = now_s();});
    inject_sub_ = create_subscription<std_msgs::msg::String>("/brain_mission/test_inject", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_inject(m->data);});
    pick_test_sub_ = create_subscription<std_msgs::msg::String>("/brain_mission/pick_test", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_pick_test(m->data);});
    pick_test_pub_ = create_publisher<std_msgs::msg::String>("/brain_mission/pick_test_result", 10);
    stage_sub_ = create_subscription<std_msgs::msg::String>("/brain_mission/stage_test", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_stage_test(m->data);});
    stage_pub_ = create_publisher<std_msgs::msg::String>("/brain_mission/stage_result", 10);
    instr_sub_ = create_subscription<std_msgs::msg::String>("/brain/instruction", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_instruction(m->data);});
    cancel_sub_ = create_subscription<std_msgs::msg::Empty>("/brain_mission/cancel", 10,
        [this](std_msgs::msg::Empty::SharedPtr) {cancel_ = true;});
    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic_, 10);
    nav2_client_ = rclcpp_action::create_client<nav2_msgs::action::NavigateToPose>(this, nav2_action_);
    // 가상 장애물 점구름(publish_virtual_obstacles가 true일 때만, 5 Hz). 기본은 끔: 집기 대상·낮은 쓰레기는
    // Nav2 코스트맵의 장애물이 아니라 집을 대상이고, 밀고 지나가도 된다. 미션 A*만 어프로치 때 둘레를 피한다.
    virt_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/brain_mission/virtual_obstacles", 5);
    if (publish_virtual_) {virt_timer_ = create_wall_timer(200ms, [this]() {publish_virtual_obstacles();});}
    // Foxglove 지도(12-08): 실물에는 /map이 없어 지도가 안 보였다 → 미션 A* 격자·물체·경로를 odom 기준으로 낸다
    publish_viz_ = declare_parameter<bool>("publish_viz", true);
    wrist_view_hz_ = declare_parameter<double>("wrist_view_hz", 5.0);
    {
      const auto latched = rclcpp::QoS(1).transient_local().reliable();
      grid_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/brain_mission/map", latched);
      items_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/brain_mission/items", latched);
      plan_pub_ = create_publisher<nav_msgs::msg::Path>("/brain_mission/plan", latched);
      if (publish_viz_) {
        viz_timer_ = create_wall_timer(1s, [this]() {
            bool ho;
            {
              std::lock_guard<std::mutex> l(mu_);
              ho = have_odom_;
            }
            if (ho) {publish_grid_viz();}
          });
      }
    }
    // 시험 진입점: {"x":..,"y":..,"standoff":..} (오도메트리) → navigate() 결과를 /brain_mission/nav_test_result로
    nav_test_pub_ = create_publisher<std_msgs::msg::String>("/brain_mission/nav_test_result", 10);
    nav_test_sub_ = create_subscription<std_msgs::msg::String>("/brain_mission/nav_test", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_nav_test(m->data);});
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>("/arm_controller/joint_trajectory", 10);
    grip_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>("/gripper_controller/joint_trajectory", 10);
    reply_pub_ = create_publisher<std_msgs::msg::String>("/brain/reply", 10);
    event_pub_ = create_publisher<factrio_interfaces::msg::RunEvent>("/brain_mission/events", 20);
    state_pub_ = create_publisher<std_msgs::msg::String>("/brain_mission/state", 10);
    wrist_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>("/brain_mission/wrist/compressed", 5);
    vla_start_pub_ = create_publisher<std_msgs::msg::String>("/vla/start", 10);
    vla_stop_pub_ = create_publisher<std_msgs::msg::Empty>("/vla/stop", 10);
    RCLCPP_INFO(get_logger(), "brain_mission_node ready (brain=%s, dry_run=%s, arm_mode=%s, rag=%s, bag_dir=%s)", url_.c_str(),
      dry_run_ ? "true" : "false", arm_mode_.c_str(), rag_dir_.c_str(), bag_dir_.c_str());
  }

  ~BrainMission() override
  {
    cancel_ = true;
    if (worker_.joinable()) {worker_.join();}
    stop_base();
    if (bag_.running()) {bag_.stop();}
  }

private:
  // ---------------------------------------------------------------- 공용
  double now_s() {return get_clock()->now().seconds();}
  // 미션 시계: use_sim_time이면 /clock(시뮬 실시간 배율이 1이 아니어도 대기·시간 제한이 맞다), 아니면 단조 시계.
  // 시간 계산은 steady_clock::time_point 산술 그대로 쓰고, 값만 이 시계에서 가져온다.
  std::chrono::steady_clock::time_point mnow() const
  {
    return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(mclk_->now().nanoseconds()));
  }
  template<class R, class P>
  void msleep(std::chrono::duration<R, P> d)
  {
    mclk_->sleep_for(rclcpp::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(d)));
  }

  Pose pose()
  {
    std::lock_guard<std::mutex> l(mu_);
    return pose_;
  }

  void event(const std::string & st, const std::string & why)
  {
    factrio_interfaces::msg::RunEvent e;
    e.header.stamp = get_clock()->now();
    e.run_id = run_id_;
    e.state = st;
    e.reason = why;
    event_pub_->publish(e);
    RCLCPP_INFO(get_logger(), "[%s] %s", st.c_str(), why.c_str());
  }

  void reply(const std::string & t)
  {
    if (t.empty()) {return;}
    std_msgs::msg::String m;
    m.data = t;
    reply_pub_->publish(m);
    RCLCPP_INFO(get_logger(), "[REPLY] %s", t.c_str());
  }

  // 두뇌 서버 HTTP(소켓 클라이언트, libcurl 없음)
  bool http(const std::string & path, const json & body, json & out, long timeout_s = 60, bool quiet = false)
  {
    factrio_http::Response r;
    try {
      r = factrio_http::request(url_, "POST", path, body.dump(), static_cast<double>(timeout_s));
    } catch (const std::exception & e) {
      if (!quiet) {RCLCPP_ERROR(get_logger(), "brain %s: %s", path.c_str(), e.what());}
      return false;
    }
    if (r.status != 200) {
      if (!quiet) {RCLCPP_ERROR(get_logger(), "brain %s: HTTP %d %s", path.c_str(), r.status, r.body.substr(0, 160).c_str());}
      return false;
    }
    try {out = json::parse(r.body);} catch (...) {return false;}
    return true;
  }

  int64_t now_ns() {return get_clock()->now().nanoseconds();}

  void sleep_for_s(double s)
  {
    for (double t = 0; t < s && !cancel_; t += 0.1) {msleep(100ms);}
  }

  // 손목 컬러 영상: 최신 것을 두고, bag 기록 중이면 작은 JPEG로 /brain_mission/wrist/compressed(bag_image_hz)
  void on_color(const sensor_msgs::msg::Image::SharedPtr & m)
  {
    const double t = now_s();
    {
      std::lock_guard<std::mutex> l(mu_);
      color_ = m;
      color_t_ = t;
    }
    // 녹화 중이면 bag_image_hz, 아니면 wrist_view_hz(Foxglove 손목 화면, 12-08: 원본 30 Hz를 Wi-Fi로 받지 않게)
    const double hz = recording_ ? bag_image_hz_ : wrist_view_hz_;
    if (hz <= 0 || t - wrist_pub_t_ < 1.0 / hz) {return;}
    wrist_pub_t_ = t;
    cv::Mat bgr = to_bgr(*m);
    if (bgr.empty()) {return;}
    cv::Mat small;
    cv::resize(bgr, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    sensor_msgs::msg::CompressedImage c;
    c.header = m->header;
    c.format = "jpeg";
    std::vector<uchar> jpg;
    cv::imencode(".jpg", small, jpg, {cv::IMWRITE_JPEG_QUALITY, 80});
    c.data.assign(jpg.begin(), jpg.end());
    wrist_pub_->publish(c);
  }

  // 손목 영상 아래쪽 55%에서 물체 색(채도 ≥ obj_sat_min 또는 밝기 ≥ obj_white_v_min) 화소 비율. 영상 없으면 -1
  double wrist_object_frac(json & dbg)
  {
    sensor_msgs::msg::Image::SharedPtr m;
    {
      std::lock_guard<std::mutex> l(mu_);
      m = color_;
    }
    if (!m) {return -1;}
    cv::Mat bgr = to_bgr(*m);
    if (bgr.empty()) {return -1;}
    cv::Mat roi = bgr(cv::Rect(0, bgr.rows * 45 / 100, bgr.cols, bgr.rows - bgr.rows * 45 / 100)), hsv;
    cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    cv::Mat mk = (ch[1] >= get_parameter("obj_sat_min").as_int()) | (ch[2] >= get_parameter("obj_white_v_min").as_int());
    const double frac = static_cast<double>(cv::countNonZero(mk)) / mk.total();
    dbg["frac"] = frac;
    return frac;
  }

  // 최신 손목 영상을 JPEG 파일로(RAG 키프레임)
  bool save_wrist_jpeg(const std::string & path)
  {
    sensor_msgs::msg::Image::SharedPtr m;
    {
      std::lock_guard<std::mutex> l(mu_);
      m = color_;
    }
    if (!m) {return false;}
    cv::Mat bgr = to_bgr(*m);
    return !bgr.empty() && cv::imwrite(path, bgr, {cv::IMWRITE_JPEG_QUALITY, 85});
  }

  // dry_run 시험용 물체·수거함 넣기: {"items":[{"kind":"can","x":0.6,"y":0.1,"lying":false}], "bins":{"30":[1.2,0.4]}}
  void on_inject(const std::string & data)
  {
    // 실제 모드에서는 allow_test_inject(트윈 시험용, 실행 중 ros2 param set 가능)일 때만 받는다
    if (!dry_run_ && !get_parameter("allow_test_inject").as_bool()) {
      RCLCPP_WARN(get_logger(), "test_inject ignored: dry_run=false and allow_test_inject=false");
      return;
    }
    json j = json::parse(data, nullptr, false);
    if (j.is_discarded()) {RCLCPP_WARN(get_logger(), "test_inject: bad json"); return;}
    try {
      std::lock_guard<std::mutex> l(inject_mu_);
      const json items = j.value("items", json::array());
      const json bins = j.value("bins", json::object());       // items()는 이름 있는 객체에(임시 객체면 반복 전에 사라짐)
      for (const auto & e : items) {
        Item it;
        it.kind = e.value("kind", std::string("can"));
        it.x = e.value("x", 0.6);
        it.y = e.value("y", 0.0);
        it.lying = e.value("lying", false);
        it.height = e.value("height", it.lying ? 0.06 : 0.12);
        it.axis = e.value("axis", 0.0);
        it.injected = true;
        injected_.push_back(it);
      }
      for (const auto & [t, xy] : bins.items()) {injected_bins_[std::stoi(t)] = {xy.at(0).get<double>(), xy.at(1).get<double>()};}
      RCLCPP_INFO(get_logger(), "test_inject queued: %zu items, %zu bins", injected_.size(), injected_bins_.size());
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "test_inject: %s", e.what());
    }
  }

  void drain_injected()
  {
    std::vector<Item> its;
    std::map<int, std::pair<double, double>> bins;
    {
      std::lock_guard<std::mutex> l(inject_mu_);
      its.swap(injected_);
      bins.swap(injected_bins_);
    }
    for (auto & it : its) {merge(it); event("TEST_INJECT", it.kind + " at (" + std::to_string(it.x).substr(0, 5) + ", " + std::to_string(it.y).substr(0, 5) + ")");}
    for (auto & [t, xy] : bins) {bins_[t] = xy; event("TEST_INJECT", "bin tag " + std::to_string(t));}
  }

  // ---------------------------------------------------------------- 라이다 격자
  bool cell(double x, double y, int & i, int & j)
  {
    i = static_cast<int>(std::floor(x / kRes)) + kN / 2;
    j = static_cast<int>(std::floor(y / kRes)) + kN / 2;
    return i >= 0 && j >= 0 && i < kN && j < kN;
  }

  void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr & m)
  {
    Pose p;
    {
      std::lock_guard<std::mutex> l(mu_);
      if (!have_odom_) {return;}
      p = pose_;
      scan_ = m;
    }
    const double t = now_s();
    const double lx = p.x - 0.036 * std::cos(p.yaw), ly = p.y - 0.036 * std::sin(p.yaw);   // base_scan(-0.036, 0)
    std::lock_guard<std::mutex> l(grid_mu_);
    for (size_t k = 0; k < m->ranges.size(); ++k) {
      const double r = m->ranges[k];
      if (!std::isfinite(r) || r < 0.12 || r > 3.5) {continue;}
      const double a = p.yaw + m->angle_min + k * m->angle_increment;
      int i, j;
      const double ca = std::cos(a), sa = std::sin(a);
      for (double d = 0.06; d < r - kRes; d += 0.5 * kRes) {
        if (cell(lx + d * ca, ly + d * sa, i, j)) {free_t_[j * kN + i] = t;}
      }
      if (cell(lx + r * ca, ly + r * sa, i, j)) {hit_t_[j * kN + i] = t;}
    }
  }

  // 차체 반경만큼 부풀린 점유 격자(지금 서 있는 자리는 비움)
  std::vector<uint8_t> occupancy(const Pose & p, bool with_virtual = true)
  {
    std::vector<uint8_t> raw(kN * kN, 0), occ(kN * kN, 0);
    const double t = now_s();
    {
      std::lock_guard<std::mutex> l(grid_mu_);
      for (int k = 0; k < kN * kN; ++k) {raw[k] = (t - hit_t_[k]) < memory_s_;}
    }
    const int rr = static_cast<int>(std::ceil(inflate_m_ / kRes));
    std::vector<std::pair<int, int>> disk;
    for (int di = -rr; di <= rr; ++di) {
      for (int dj = -rr; dj <= rr; ++dj) {
        if (di * di + dj * dj <= rr * rr) {disk.emplace_back(di, dj);}
      }
    }
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        if (!raw[j * kN + i]) {continue;}
        for (auto [di, dj] : disk) {
          const int a = i + di, b = j + dj;
          if (a >= 0 && b >= 0 && a < kN && b < kN) {occ[b * kN + a] = 1;}
        }
      }
    }
    // 라이다에 안 잡히는 낮은 물체(집을 쓰레기) — 차체가 제자리 회전해도 닿지 않게 0.28 m(뒤 모서리 반경)로 부풀린다
    const int rv = static_cast<int>(std::ceil(0.28 / kRes));
    for (const auto & [vx, vy] : with_virtual ? virtual_points() : std::vector<std::pair<double, double>>{}) {
      int vi, vj;
      if (!cell(vx, vy, vi, vj)) {continue;}
      for (int di = -rv; di <= rv; ++di) {
        for (int dj = -rv; dj <= rv; ++dj) {
          const int a = vi + di, b = vj + dj;
          if (di * di + dj * dj <= rv * rv && a >= 0 && b >= 0 && a < kN && b < kN) {occ[b * kN + a] = 1;}
        }
      }
    }
    {
      std::lock_guard<std::mutex> l(grid_mu_);
      for (int k = 0; k < kN * kN; ++k) {if (t - free_t_[k] > free_memory_s_) {occ[k] = 1;}}
    }
    int ci, cj;
    if (cell(p.x, p.y, ci, cj)) {
      const int cr = static_cast<int>(std::ceil(0.22 / kRes));
      for (int di = -cr; di <= cr; ++di) {
        for (int dj = -cr; dj <= cr; ++dj) {
          const int a = ci + di, b = cj + dj;
          if (di * di + dj * dj <= cr * cr && a >= 0 && b >= 0 && a < kN && b < kN) {occ[b * kN + a] = 0;}
        }
      }
    }
    return occ;
  }

  // 목표점에서 standoff 거리 고리(±4 cm) 중 빈 칸까지 A*. → 오도메트리 경유점(빈 벡터면 길 없음)
  // with_virtual false: 낮은 물체를 밀고 지나가는 계획. ring_tol: 목표 고리 너비(standoff ± tol, 바깥쪽만 넓힐 때 ring_out)
  std::vector<std::pair<double, double>> plan(const Pose & p, double tx, double ty, double standoff, bool with_virtual = true,
    double ring_out = 0.04)
  {
    const auto occ = occupancy(p, with_virtual);
    int si, sj;
    if (!cell(p.x, p.y, si, sj)) {return {};}
    auto goal = [&](int i, int j) {
        const double x = (i - kN / 2 + 0.5) * kRes, y = (j - kN / 2 + 0.5) * kRes;
        const double d = std::hypot(x - tx, y - ty);
        return standoff > 0 ? (d - standoff >= -0.04 && d - standoff <= ring_out) : d <= 0.05;
      };
    std::vector<double> dist(kN * kN, 1e18);
    std::vector<int> prev(kN * kN, -1);
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    dist[sj * kN + si] = 0;
    pq.push({0, sj * kN + si});
    int end = -1;
    while (!pq.empty()) {
      auto [d, c] = pq.top();
      pq.pop();
      if (d > dist[c]) {continue;}
      const int i = c % kN, j = c / kN;
      if (goal(i, j) && !occ[c]) {end = c; break;}
      for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
          if (!di && !dj) {continue;}
          const int a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= kN || b >= kN) {continue;}
          const int n = b * kN + a;
          if (occ[n]) {continue;}
          const double nd = d + std::hypot(di, dj);
          if (nd < dist[n]) {dist[n] = nd; prev[n] = c; pq.push({nd, n});}
        }
      }
    }
    if (end < 0) {return {};}
    std::vector<int> cells;
    for (int c = end; c >= 0; c = prev[c]) {cells.push_back(c);}
    std::reverse(cells.begin(), cells.end());
    auto clear = [&](int a, int b) {                         // 두 칸 사이 직선이 비었는지
        const int ai = a % kN, aj = a / kN, bi = b % kN, bj = b / kN;
        const int k = std::max({std::abs(bi - ai), std::abs(bj - aj), 1});
        for (int s = 0; s <= k; ++s) {
          const int x = ai + (bi - ai) * s / k, y = aj + (bj - aj) * s / k;
          if (occ[y * kN + x]) {return false;}
        }
        return true;
      };
    std::vector<std::pair<double, double>> pts;
    size_t i = 0;
    while (i + 1 < cells.size()) {
      size_t j = cells.size() - 1;
      while (j > i + 1 && !clear(cells[i], cells[j])) {--j;}
      pts.emplace_back((cells[j] % kN - kN / 2 + 0.5) * kRes, (cells[j] / kN - kN / 2 + 0.5) * kRes);
      i = j;
    }
    return pts;
  }

  // ---------------------------------------------------------------- 주행
  void twist(double v, double w)
  {
    if (dry_run_) {return;}
    geometry_msgs::msg::TwistStamped t;
    t.header.stamp = get_clock()->now();
    t.header.frame_id = "base_link";
    t.twist.linear.x = v;
    t.twist.angular.z = w;
    cmd_pub_->publish(t);
  }

  void stop_base()
  {
    for (int k = 0; k < 3; ++k) {twist(0, 0); std::this_thread::sleep_for(30ms);}
  }

  // 차체 앞 모서리(0.125 m)에서 margin 안, 폭 ±0.19 m에 라이다 점이 있으면 true
  bool front_blocked(double margin)
  {
    sensor_msgs::msg::LaserScan::SharedPtr s;
    {
      std::lock_guard<std::mutex> l(mu_);
      s = scan_;
    }
    if (!s) {return false;}
    for (size_t k = 0; k < s->ranges.size(); ++k) {
      const double r = s->ranges[k];
      if (!std::isfinite(r) || r < 0.12) {continue;}
      const double a = s->angle_min + k * s->angle_increment;
      const double x = -0.036 + r * std::cos(a), y = r * std::sin(a);
      if (x > 0.10 && x < 0.125 + margin && std::abs(y) < 0.19) {return true;}
    }
    return false;
  }

  bool rotate_to(double yaw, double tol = 0.087)
  {
    tol = std::max(tol, 0.087);   // 5 deg 이하 진동 방지
    if (dry_run_) {return true;}
    const auto t0 = mnow();
    while (!cancel_ && mnow() - t0 < 15s) {
      if (!odom_fresh()) {event("NAV_ERROR", "odometry stale; stopping"); break;}
      const double e = wrap(yaw - pose().yaw);
      if (std::abs(e) < tol) {break;}
      twist(0, std::clamp(1.5 * e, -wmax_, wmax_));
      msleep(50ms);
    }
    stop_base();
    return !cancel_;
  }

  // 목표까지 A* 경로를 따라감. 앞이 막히면 멈추고 다시 계획, 길이 없으면 기다렸다가 다시. → "ok" | "no_path" | "blocked" | "cancelled"
  // auto_lk: nav2 백엔드에서 팔이 lk가 아니면 먼저 lk로 접고 간다(미션 흐름). false면 접지 않고 navigate_nav2가 거부(검사 f4)
  std::string navigate(double tx, double ty, double standoff, int & estops, json & info, bool auto_lk = true)
  {
    info["backend"] = nav_backend_;
    if (nav_backend_ == "nav2" && auto_lk && !dry_run_) {
      namespace sf = factrio_brain_mission::safety;
      double dq = 0;
      {
        std::lock_guard<std::mutex> l(mu_);
        for (int i = 0; i < 4; ++i) {dq = std::max(dq, std::abs(q_[i] - sf::kLook[i]));}
      }
      if (dq > nav2_lk_tol_) {
        info["folded_to_lk"] = travel();
        event("NAV_LK", std::string("arm folded to lk before Nav2 (was ") + std::to_string(dq).substr(0, 5) + " rad off)" +
          (info["folded_to_lk"].get<bool>() ? "" : " - FAILED"));
      }
    }
    if (nav_backend_ == "nav2") {
      const std::string r = navigate_nav2(tx, ty, standoff, info);
      // Nav2가 멈추거나(stalled) 막히거나 시간 초과면 남은 구간은 미션 A* 주행기(라이다로 본 빈 칸만 지나감)가 맡는다.
      // 트윈에서 MPPI가 (1) 벽 두 개에서 0.32 m인 구석 목표 0.29 m 앞, (2) 칸막이 끝이 0.33 m 앞에 있는 출발점에서
      // 제자리로 떨다 진척 검사·시간 초과로 끝났다. 넘겨받는 거리 상한은 nav2_handoff_m.
      if ((r == "stalled" || r == "blocked" || r == "timeout") && info.contains("goal")) {
        const Pose p = pose();
        const double gx = info["goal"][0].get<double>(), gy = info["goal"][1].get<double>();
        const double left = std::hypot(gx - p.x, gy - p.y);
        info["nav2_result"] = r;
        info["nav2_left_m"] = left;
        if (left <= nav2_handoff_m_ && !cancel_) {
          event("NAV_HANDOFF", "nav2 " + r + " " + std::to_string(left).substr(0, 4) + " m from the goal; mission A* drive takes over");
          json local;
          std::string lr = navigate_astar(tx, ty, standoff, estops, local);
          info["handoff"] = local;
          info["handoff_result"] = lr;
          if (lr != "ok" && lr != "cancelled" && !cancel_) {
            // 둘 다 실패: 끼였을 수 있다 → 라이다로 앞·뒤 중 트인 쪽으로 조금 빠져나와 한 번 더 A*
            json esc;
            if (escape(esc)) {
              json local2;
              lr = navigate_astar(tx, ty, standoff, estops, local2);
              info["after_escape"] = local2;
              info["handoff_result"] = lr;
            }
            info["escape"] = esc;
          }
          return lr;
        }
      }
      return r;
    }
    return navigate_astar(tx, ty, standoff, estops, info);
  }

  std::string navigate_astar(double tx, double ty, double standoff, int & estops, json & info)
  {
    const auto t_start = mnow();
    double waited = 0;
    int replans = 0;
    while (!cancel_) {
      const Pose p = pose();
      if (std::hypot(p.x - tx, p.y - ty) <= standoff + 0.05) {info["replans"] = replans; return "ok";}
      auto pts = plan(p, tx, ty, standoff);
      // 막혔을 때 차례로: (1) 수거함 등 standoff 목표는 바깥 고리를 0.10 m까지 넓히고 (2) 낮은 물체는 밀고 지나간다
      if (pts.empty() && standoff > 0) {
        pts = plan(p, tx, ty, standoff, true, 0.10);
        if (!pts.empty()) {info["ring_widened"] = true; event("NAV_RING", "standoff ring widened to +0.10 m");}
      }
      if (pts.empty() && push_low_objects_ && !virtual_points().empty()) {
        pts = plan(p, tx, ty, standoff, false, standoff > 0 ? 0.10 : 0.04);
        if (!pts.empty()) {
          info["push_low_objects"] = true;
          event("NAV_PUSH", "no path around low objects; planning through them (pushable trash)");
        }
      }
      if (pts.empty()) {
        if (dry_run_) {info["error"] = "no path (dry_run: not waiting)"; return "no_path";}
        if (waited >= wait_s_) {info["waited_s"] = waited; return occupancy_static_blocked() ? "no_path" : "blocked";}
        if (waited == 0) {event("NAV_WAIT", "no path; waiting for the obstacle to clear");}
        stop_base();
        msleep(1s);
        waited += 1.0;
        continue;
      }
      info["path_points"] = pts.size();
      {
        std::lock_guard<std::mutex> l(virt_mu_);
        last_plan_ = pts;
      }
      if (dry_run_) {
        json path = json::array();
        for (auto & q : pts) {path.push_back({std::round(q.first * 1000) / 1000, std::round(q.second * 1000) / 1000});}
        info["path"] = path;
        event("NAV_PLAN", "dry_run path " + std::to_string(pts.size()) + " points to (" + std::to_string(tx).substr(0, 5) +
          ", " + std::to_string(ty).substr(0, 5) + ")");
        return "ok";
      }
      bool replan = false;
      for (size_t k = 0; k < pts.size() && !cancel_ && !replan; ++k) {
        const auto [wx, wy] = pts[k];
        const auto t_seg = mnow();
        Pose prog = pose();
        auto t_prog = mnow();
        while (!cancel_) {
          if (!odom_fresh()) {stop_base(); event("NAV_ERROR", "odometry stale; stopping"); info["error"] = "odom stale"; return "blocked";}
          const Pose q = pose();
          // 명령을 내는데 nav_stuck_s 동안 위치(1 cm)·방향(3°)이 안 바뀌면 끼인 것: 구간 시간(30 s)을 다 기다리지 않고 막힘으로 돌려준다
          // (트윈: 뒤가 벽에 붙어 회전이 막힌 채 30 s × 여러 번을 기다렸다 — 시뮬 0.3배속이면 실제로 10분 넘게)
          if (std::hypot(q.x - prog.x, q.y - prog.y) > 0.01 || std::abs(wrap(q.yaw - prog.yaw)) > 0.05) {prog = q; t_prog = mnow();}
          else if (mnow() - t_prog > std::chrono::duration<double>(nav_stuck_s_)) {
            stop_base();
            event("NAV_STUCK", "commanded but not moving for " + std::to_string(nav_stuck_s_).substr(0, 3) + " s; giving up this drive");
            info["stuck"] = true;
            info["replans"] = replans;
            return "blocked";
          }
          const double dx = wx - q.x, dy = wy - q.y, d = std::hypot(dx, dy);
          if (d < 0.05) {break;}
          const double e = wrap(std::atan2(dy, dx) - q.yaw);
          double v = std::abs(e) > 0.4 ? 0.0 : std::min(vmax_, 0.6 * d + 0.03);
          if (v > 0 && front_blocked(stop_m_)) {                  // 비상 정지 전에 미리 멈추고 다시 계획
            stop_base();
            ++estops;
            event("NAV_STOP", "obstacle ahead; replanning");
            msleep(700ms);
            replan = true;
            break;
          }
          twist(v, std::clamp(1.5 * e, -wmax_, wmax_));
          msleep(50ms);
          if (mnow() - t_seg > 30s) {replan = true; break;}
        }
      }
      stop_base();
      if (!replan) {info["replans"] = replans; return "ok";}     // 계획한 경로 끝(목표 고리)까지 왔으면 도착
      ++replans;
      if (mnow() - t_start > 180s) {info["replans"] = replans; return "blocked";}
    }
    stop_base();
    return "cancelled";
  }

  // Nav2 NavigateToPose로 (tx, ty)(오도메트리)까지. standoff > 0이면 지금 자리에서 목표 쪽 직선 위, 목표에서 standoff 떨어진 점.
  // 이동 전 팔이 lk 자세인지 본다(footprint가 lk 기준). 결과: ok | rejected | no_path | blocked | timeout | stalled | cancelled
  std::string navigate_nav2(double tx, double ty, double standoff, json & info)
  {
    namespace sf = factrio_brain_mission::safety;
    sf::J q{};
    bool have_q = false;
    {
      std::lock_guard<std::mutex> l(mu_);
      have_q = have_q_;
      for (int i = 0; i < 4; ++i) {q[i] = q_[i];}
    }
    double dq = 0;
    for (int i = 0; i < 4; ++i) {dq = std::max(dq, std::abs(q[i] - sf::kLook[i]));}
    info["arm_lk_err_rad"] = dq;
    if (!have_q || dq > nav2_lk_tol_) {
      const std::string why = have_q ? "arm not in the look (lk) pose: max joint error " + std::to_string(dq).substr(0, 5) + " rad" :
        "no /joint_states";
      event("NAV_REJECT", why);
      info["error"] = why;
      return "rejected";
    }
    if (dry_run_) {info["error"] = "dry_run: nav2 goal not sent"; return "ok";}
    if (!nav2_client_->wait_for_action_server(std::chrono::seconds(3))) {
      event("NAV_REJECT", "nav2 action server '" + nav2_action_ + "' not available");
      info["error"] = "nav2 server not available";
      return "rejected";
    }
    const Pose p = pose();
    double gx = tx, gy = ty;
    double yaw = std::atan2(ty - p.y, tx - p.x);
    const double d = std::hypot(tx - p.x, ty - p.y);
    if (standoff > 0 && d > standoff) {gx = tx - standoff * std::cos(yaw); gy = ty - standoff * std::sin(yaw);}
    nav2_msgs::action::NavigateToPose::Goal goal;
    goal.pose.header.frame_id = "odom";
    goal.pose.header.stamp = rclcpp::Time(0, 0, get_clock()->get_clock_type());
    goal.pose.pose.position.x = gx;
    goal.pose.pose.position.y = gy;
    goal.pose.pose.orientation.z = std::sin(yaw / 2);
    goal.pose.pose.orientation.w = std::cos(yaw / 2);
    info["goal"] = {gx, gy, yaw * 180 / M_PI};
    auto gh_future = nav2_client_->async_send_goal(goal);
    if (gh_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready || !gh_future.get()) {
      event("NAV_REJECT", "nav2 rejected the goal");
      info["error"] = "goal rejected by nav2";
      return "rejected";
    }
    auto gh = gh_future.get();
    auto res_future = nav2_client_->async_get_result(gh);
    const auto t0 = mnow();
    double best = 1e9;
    auto t_best = mnow();
    auto t_det = mnow();
    while (true) {
      if (res_future.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready) {break;}
      if (drive_detect_s_ > 0 && mnow() - t_det > std::chrono::duration<double>(drive_detect_s_)) {t_det = mnow(); drive_detect();}
      if (cancel_) {nav2_client_->async_cancel_goal(gh); stop_base(); info["error"] = "cancelled"; return "cancelled";}
      // nav2_stall_s 동안 목표 쪽으로 2 cm도 못 다가가면 끊는다(navigate()가 남은 구간을 맡는다)
      const Pose c = pose();
      const double dg = std::hypot(gx - c.x, gy - c.y);
      if (dg < best - 0.02) {best = dg; t_best = mnow();}
      if (mnow() - t_best > std::chrono::duration<double>(nav2_stall_s_)) {
        nav2_client_->async_cancel_goal(gh);
        stop_base();
        info["error"] = "no progress toward the goal";
        info["nav2_s"] = std::chrono::duration<double>(mnow() - t0).count();
        return "stalled";
      }
      if (mnow() - t0 > std::chrono::duration<double>(nav2_timeout_s_)) {
        nav2_client_->async_cancel_goal(gh);
        stop_base();
        event("NAV_ERROR", "nav2 goal timed out after " + std::to_string(nav2_timeout_s_).substr(0, 5) + " s");
        info["error"] = "timeout";
        return "timeout";
      }
    }
    const auto wr = res_future.get();
    info["nav2_s"] = std::chrono::duration<double>(mnow() - t0).count();
    if (wr.result) {
      info["nav2_error_code"] = wr.result->error_code;
      info["nav2_error_msg"] = wr.result->error_msg;
    }
    if (wr.code == rclcpp_action::ResultCode::SUCCEEDED) {return "ok";}
    const std::string msg = wr.result ? wr.result->error_msg : std::string();
    event("NAV_ERROR", std::string("nav2 ") + (wr.code == rclcpp_action::ResultCode::CANCELED ? "canceled" : "aborted") +
      (msg.empty() ? "" : ": " + msg));
    info["error"] = msg.empty() ? "aborted" : msg;
    // 경로 없음(계획 실패)과 막힘(주행 중 실패)을 Nav2 오류 코드로 나눈다: 200번대 ComputePathToPose(계획),
    // 100번대 FollowPath(주행: 진척 실패 105, 제어 없음 106 등). 코드가 없으면(0·9000번대) 막힘으로 본다.
    // (예전에는 문구로 나눠 MPPI "Optimizer fail to compute path"가 경로 없음으로 잘못 분류됐다)
    const int code = wr.result ? static_cast<int>(wr.result->error_code) : 0;
    return code >= 200 && code < 300 ? "no_path" : "blocked";
  }

  void set_virtual(std::vector<std::pair<double, double>> v)
  {
    std::lock_guard<std::mutex> l(virt_mu_);
    virt_obs_ = std::move(v);
  }
  std::vector<std::pair<double, double>> virtual_points()
  {
    std::lock_guard<std::mutex> l(virt_mu_);
    auto v = virt_obs_;
    v.insert(v.end(), floor_obs_.begin(), floor_obs_.end());
    return v;
  }

  // 파노라마·스캔으로 지도에 올린 바닥 쓰레기(아직 처리 안 한 것)를 A* 장애물로(12-08: 다른 쓰레기를 치고 밀던 문제).
  // 목표(ex_x, ex_y) 15 cm 안은 뺀다. 미션 스레드에서만 부른다(items_에 잠금이 없다).
  void refresh_floor_obs(std::optional<std::pair<double, double>> exclude = std::nullopt)
  {
    std::vector<std::pair<double, double>> v;
    for (const auto & e : items_) {
      if (e.state != "floor" || !e.result.empty() || e.kind == "none") {continue;}
      if (exclude && std::hypot(e.x - exclude->first, e.y - exclude->second) < 0.15) {continue;}
      if (e.lying) {
        for (double k : {-0.05, 0.0, 0.05}) {v.push_back({e.x + k * std::cos(e.axis), e.y + k * std::sin(e.axis)});}
      } else {
        v.push_back({e.x, e.y});
      }
    }
    {
      std::lock_guard<std::mutex> l(virt_mu_);
      floor_obs_ = std::move(v);
    }
    publish_items_viz(exclude);
  }

  // Foxglove: 지도에 올린 물체(종류별 색·이름, 목표는 노란 고리). 미션 스레드에서만 부른다.
  void publish_items_viz(std::optional<std::pair<double, double>> target = std::nullopt)
  {
    if (!publish_viz_) {return;}
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del);
    const auto stamp = get_clock()->now();
    int id = 0;
    auto color = [](const std::string & k, visualization_msgs::msg::Marker & m) {
        m.color.a = 0.9f;
        if (k == "can") {m.color.r = 0.75f; m.color.g = 0.75f; m.color.b = 0.8f;}
        else if (k == "bottle" || k == "pet_bottle") {m.color.r = 0.2f; m.color.g = 0.6f; m.color.b = 1.0f;}
        else if (k == "carton" || k == "paper_pack" || k == "paper") {m.color.r = 0.9f; m.color.g = 0.75f; m.color.b = 0.3f;}
        else {m.color.r = 1.0f; m.color.g = 0.3f; m.color.b = 0.3f;}
      };
    for (const auto & e : items_) {
      if (e.kind == "none") {continue;}
      visualization_msgs::msg::Marker m;
      m.header.frame_id = "odom";
      m.header.stamp = stamp;
      m.ns = "items";
      m.id = id++;
      m.type = visualization_msgs::msg::Marker::CUBE;
      m.pose.position.x = e.x;
      m.pose.position.y = e.y;
      m.pose.position.z = 0.03;
      m.pose.orientation.z = std::sin(0.5 * e.axis);
      m.pose.orientation.w = std::cos(0.5 * e.axis);
      m.scale.x = e.lying ? 0.12 : 0.06;
      m.scale.y = 0.06;
      m.scale.z = std::max(0.03, e.height);
      color(e.kind, m);
      if (e.state != "floor" || !e.result.empty()) {m.color.a = 0.25f;}   // 처리한 물체는 흐리게
      ma.markers.push_back(m);
      visualization_msgs::msg::Marker t = m;
      t.ns = "labels";
      t.id = id++;
      t.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      t.text = e.kind + (e.state != "floor" ? "(" + e.state + ")" : "");
      t.pose.position.z = 0.16;
      t.scale.x = t.scale.y = 0.0;
      t.scale.z = 0.05;
      t.color.r = t.color.g = t.color.b = 1.0f;
      t.color.a = 1.0f;
      ma.markers.push_back(t);
    }
    if (target) {
      visualization_msgs::msg::Marker r;
      r.header.frame_id = "odom";
      r.header.stamp = stamp;
      r.ns = "target";
      r.id = id++;
      r.type = visualization_msgs::msg::Marker::CYLINDER;
      r.pose.position.x = target->first;
      r.pose.position.y = target->second;
      r.pose.position.z = 0.005;
      r.pose.orientation.w = 1.0;
      r.scale.x = r.scale.y = 0.20;
      r.scale.z = 0.01;
      r.color.r = 1.0f;
      r.color.g = 0.9f;
      r.color.b = 0.0f;
      r.color.a = 0.6f;
      ma.markers.push_back(r);
    }
    items_pub_->publish(ma);
  }

  // Foxglove: A* 격자 지도(라이다 장애물 + 부풀림 + 가상 장애물, odom)와 마지막 경로. 1 Hz 타이머(잠금 있는 것만 읽는다)
  void publish_grid_viz()
  {
    const Pose p = pose();
    const auto occ = occupancy(p, true);
    nav_msgs::msg::OccupancyGrid g;
    g.header.frame_id = "odom";
    g.header.stamp = get_clock()->now();
    g.info.resolution = static_cast<float>(kRes);
    g.info.width = kN;
    g.info.height = kN;
    g.info.origin.position.x = -0.5 * kN * kRes;
    g.info.origin.position.y = -0.5 * kN * kRes;
    g.info.origin.orientation.w = 1.0;
    g.data.resize(occ.size());
    for (size_t k = 0; k < occ.size(); ++k) {g.data[k] = occ[k] ? 100 : 0;}
    grid_pub_->publish(g);
    nav_msgs::msg::Path path;
    path.header = g.header;
    {
      std::lock_guard<std::mutex> l(virt_mu_);
      for (const auto & [x, y] : last_plan_) {
        geometry_msgs::msg::PoseStamped ps;
        ps.header = g.header;
        ps.pose.position.x = x;
        ps.pose.position.y = y;
        ps.pose.orientation.w = 1.0;
        path.poses.push_back(ps);
      }
    }
    plan_pub_->publish(path);
  }

  void publish_virtual_obstacles()
  {
    const auto pts = virtual_points();
    if (pts.empty()) {return;}
    sensor_msgs::msg::PointCloud2 pc;
    pc.header.frame_id = "odom";
    pc.header.stamp = get_clock()->now();
    sensor_msgs::PointCloud2Modifier mod(pc);
    mod.setPointCloud2FieldsByString(1, "xyz");
    // 점마다 둘레 반경 3 cm(누운 캔 반지름 정도)에 8점을 더해 물체 덩어리로. 6 cm로 키우면 코스트맵 팽창이
    // 벽과 물체 사이 길을 막아 Nav2가 "Failed to make progress"로 끝났다(트윈에서 확인).
    mod.resize(pts.size() * 9);
    sensor_msgs::PointCloud2Iterator<float> x(pc, "x"), y(pc, "y"), z(pc, "z");
    for (const auto & [px, py] : pts) {
      for (int k = 0; k < 9; ++k, ++x, ++y, ++z) {
        const double a = k * M_PI / 4, r = k == 8 ? 0.0 : 0.03;
        *x = static_cast<float>(px + r * std::cos(a));
        *y = static_cast<float>(py + r * std::sin(a));
        *z = 0.05f;
      }
    }
    virt_pub_->publish(pc);
  }

  void on_nav_test(const std::string & data)
  {
    if (busy_.exchange(true)) {RCLCPP_WARN(get_logger(), "nav_test: busy"); return;}
    if (worker_.joinable()) {worker_.join();}
    cancel_ = false;
    worker_ = std::thread([this, data]() {
        json r = json::parse(data, nullptr, false), out;
        try {
          if (r.is_discarded()) {throw std::runtime_error("bad json");}
          int estops = 0;
          json info;
          out["result"] = navigate(r.value("x", 0.0), r.value("y", 0.0), r.value("standoff", 0.0), estops, info,
            r.value("auto_lk", false));   // 검사 입구: 기본은 접지 않고 lk 검사로 거부되는지 본다(f4)
          out["info"] = info;
          const Pose p = pose();
          out["final"] = {p.x, p.y, p.yaw * 180 / M_PI};
        } catch (const std::exception & e) {out["result"] = "error"; out["error"] = e.what();}
        std_msgs::msg::String m;
        m.data = out.dump();
        nav_test_pub_->publish(m);
        busy_ = false;
      });
  }

  bool occupancy_static_blocked() {return true;}   // 동적·정적 구분은 아직 없음(기다린 뒤에도 길이 없으면 경로 없음)

  // ---------------------------------------------------------------- 인식
  std::optional<tf2::Transform> tf_to_base(const std::string & frame, const std::string & target = "base_link")
  {
    try {
      const auto t = tf_buf_.lookupTransform(target, frame, tf2::TimePointZero, 200ms);
      tf2::Transform tr;
      tr.setOrigin({t.transform.translation.x, t.transform.translation.y, t.transform.translation.z});
      tr.setRotation({t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w});
      return tr;
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "tf %s->base_link: %s", frame.c_str(), e.what());
      return std::nullopt;
    }
  }

  factrio_interfaces::msg::RgbdFrame::SharedPtr fresh_rgbd(double after_s, double timeout = 3.0)
  {
    const auto t0 = mnow();
    while (mnow() - t0 < std::chrono::duration<double>(timeout)) {
      {
        std::lock_guard<std::mutex> l(mu_);
        if (rgbd_ && rgbd_t_ >= after_s) {return rgbd_;}
      }
      msleep(50ms);
    }
    std::lock_guard<std::mutex> l(mu_);
    return rgbd_;
  }

  // 바닥 쓰레기 찾기: 깊이(/rgbd/frame)가 되면 깊이로, 안 되면(깊이 장애·릴레이 없음) RGB + TF 바닥 광선 교차 폴백.
  // 잘라 낸 영상을 PC SmolVLM2(/v1/classify)에 물어 종류를 정한다.
  std::vector<Item> detect_trash(json & dbg, bool classify = true, bool around = false)
  {
    if (!force_rgb_) {
      factrio_interfaces::msg::RgbdFrame::SharedPtr f;
      {
        std::lock_guard<std::mutex> l(mu_);
        if (rgbd_ && now_s() - rgbd_t_ < 2.0) {f = rgbd_;}
      }
      std::string why = "no /rgbd/frame";
      if (f) {
        f = fresh_rgbd(now_s() + 0.1, 1.5);
        why.clear();
        auto out = detect_trash_depth(f, dbg, classify, why, around);
        if (why.empty()) {
          dbg["mode"] = "depth";
          if (!out.empty()) {floor_empty_streak_ = 0;}   // 깊이로 물체를 보면 RGB 빈 프레임 연속도 끊긴다
          return out;
        }
      }
      dbg["depth_unavailable"] = why;
    }
    if (!rgb_fallback_) {dbg["error"] = "depth unavailable and rgb_fallback=false"; return {};}
    json rd;
    auto out = detect_trash_rgb(rd, classify);
    dbg["mode"] = "rgb_fallback";
    dbg["rgb"] = rd;
    return out;
  }

  // RGB 폴백: 손목 D435 컬러(없으면 차체 Pi 카메라) + camera_info + TF(카메라 → floor_frame)로 바닥 z=0 광선 교차
  // /v1/classify 응답의 bbox(잘라 낸 사진 기준 정규화 [x0,y0,x1,y1]) → 원본 영상 화소.
  // bottom=true면 아래 가운데(바닥 접점), 아니면 가운데. bbox가 없거나 이상하면 false(호출한 쪽은 원래 위치 사용).
  static bool bbox_px(const json & r, const cv::Rect & roi, cv::Point2d & out, bool bottom)
  {
    if (!r.is_object() || !r.contains("bbox") || !r["bbox"].is_array() || r["bbox"].size() != 4) {return false;}
    double b[4];
    for (int i = 0; i < 4; ++i) {
      if (!r["bbox"][i].is_number()) {return false;}
      b[i] = std::clamp(r["bbox"][i].get<double>(), 0.0, 1.0);
    }
    if (b[2] - b[0] < 0.02 || b[3] - b[1] < 0.02) {return false;}
    out.x = roi.x + 0.5 * (b[0] + b[2]) * roi.width;
    out.y = roi.y + (bottom ? b[3] : 0.5 * (b[1] + b[3])) * roi.height;
    return true;
  }

  std::vector<Item> detect_trash_rgb(json & dbg, bool classify, const std::string & force_src = "")
  {
    const std::string src = force_src.empty() ? rgb_source_ : force_src;   // auto | wrist | body
    std::vector<Item> out;
    sensor_msgs::msg::Image::SharedPtr wimg;
    sensor_msgs::msg::CompressedImage::SharedPtr bimg;
    sensor_msgs::msg::CameraInfo::SharedPtr info;
    {
      std::lock_guard<std::mutex> l(mu_);
      const double t = now_s();
      if (src != "body" && color_ && cinfo_ && t - color_t_ < 1.0) {wimg = color_; info = cinfo_;}
      else if (src != "wrist" && body_ && binfo_ && t - body_t_ < 2.0) {bimg = body_; info = binfo_;}
    }
    if (!info) {dbg["error"] = "no fresh camera image (wrist /camera/color/image_raw or /body_cam)"; return out;}
    cv::Mat bgr = wimg ? to_bgr(*wimg) : decode(bimg->data, cv::IMREAD_COLOR);
    if (bgr.empty()) {dbg["error"] = "decode failed"; return out;}
    const std::string frame = !info->header.frame_id.empty() ? info->header.frame_id :
      (wimg ? "camera_color_optical_frame" : "pi_camera_optical_frame");
    auto T = tf_to_base(frame, floor_frame_);
    if (!T) {dbg["error"] = "no tf " + frame + " -> " + floor_frame_; return out;}
    const double sx = info->width > 0 ? static_cast<double>(bgr.cols) / info->width : 1.0;
    factrio_brain_mission::FloorCamera cam;
    cam.fx = info->k[0] * sx; cam.fy = info->k[4] * sx; cam.cx = info->k[2] * sx; cam.cy = info->k[5] * sx;
    const tf2::Matrix3x3 & B = T->getBasis();
    cam.R = cv::Matx33d(B[0][0], B[0][1], B[0][2], B[1][0], B[1][1], B[1][2], B[2][0], B[2][1], B[2][2]);
    cam.t = cv::Vec3d(T->getOrigin().x(), T->getOrigin().y(), T->getOrigin().z());
    factrio_brain_mission::FloorParams prm;
    auto blobs = factrio_brain_mission::detect_floor_blobs(bgr, cam, prm, &dbg);
    // 연속 빈 프레임: 물체 덩어리가 없으면 카운트, 보이면 0으로 되돌린다(호출한 쪽이 다음 탐색/회전으로 넘김)
    if (blobs.empty()) {++floor_empty_streak_;} else {floor_empty_streak_ = 0;}
    dbg["empty_streak"] = floor_empty_streak_;
    const Pose p = pose();
    json cls = json::array();
    for (auto & b : blobs) {
      std::vector<uchar> jpg;
      cv::imencode(".jpg", bgr(b.roi), jpg, {cv::IMWRITE_JPEG_QUALITY, 90});
      json r;
      std::string kind = classify ? "none" : "object";
      if (classify && http("/v1/classify", json{{"jpeg_b64", b64(jpg)}}, r, 90)) {kind = valid_kind(r.value("kind", std::string("none")));}
      cls.push_back({{"kind", kind}, {"scores", r.is_object() ? r.value("scores", json::object()) : json::object()}, {"base", {b.x, b.y}}, {"height", b.height},
        {"length", b.length}, {"bbox", r.is_object() && r.contains("bbox") ? r["bbox"] : json()}});
      if (kind == "none") {continue;}
      // VLM bbox가 있으면 덩어리 중심 대신 bbox 아래 가운데(바닥 접점) 광선을 z=0에 교차시켜 위치를 다시 잡는다.
      double bx = b.x, by = b.y;
      cv::Point2d bp;
      if (bbox_px(r, b.roi, bp, true)) {
        const cv::Vec3d d = cam.R * cv::Vec3d((bp.x - cam.cx) / cam.fx, (bp.y - cam.cy) / cam.fy, 1.0);
        if (d[2] < -1e-6) {
          const double s = -cam.t[2] / d[2], fx2 = cam.t[0] + s * d[0], fy2 = cam.t[1] + s * d[1];
          if (std::hypot(fx2 - b.x, fy2 - b.y) < bbox_max_shift_m_) {bx = fx2; by = fy2; cls.back()["bbox_base"] = {bx, by};}
        }
      }
      Item it;
      it.kind = kind;
      it.x = p.x + std::cos(p.yaw) * bx - std::sin(p.yaw) * by;
      it.y = p.y + std::sin(p.yaw) * bx + std::cos(p.yaw) * by;
      it.height = b.height;
      it.lying = b.height < 0.075;
      it.axis = p.yaw + b.axis;
      out.push_back(it);
    }
    dbg["source"] = wimg ? "wrist" : "body";
    dbg["frame"] = frame;
    dbg["classified"] = cls;
    return out;
  }

  // 깊이로 바닥 위 물체 덩어리를 찾는다. 깊이를 못 쓰면 why에 이유를 넣고 빈 결과(호출한 쪽이 RGB 폴백).
  // Depth Pro 2(/v1/depth): RGB에서 단안 깊이 생성(D435가 있으면 유효 픽셀로 스케일 정렬). 실패 시 D435 폴백.
  cv::Mat maybe_depth_pro2(const factrio_interfaces::msg::RgbdFrame::SharedPtr & f, const cv::Mat & d435, json & dbg)
  {
    if (!use_depth_pro2_ || !f || f->color.data.empty()) {return d435;}
    json req = {{"jpeg_b64", b64(f->color.data)}};
    if (f->camera_info.k[0] > 0) {req["f_px"] = f->camera_info.k[0];}
    if (!f->depth.data.empty()) {req["d435_png_b64"] = b64(f->depth.data);}
    json r;
    if (!http("/v1/depth", req, r, 30) || !r.is_object() || !r.contains("depth_png_b64")) {
      dbg["depth_pro2"] = {{"ok", false}, {"why", r.is_object() ? r.value("error", std::string("http")) : std::string("http")}};
      return d435;
    }
    auto bytes = b64_decode(r["depth_png_b64"].get<std::string>());
    cv::Mat dp = decode(bytes, cv::IMREAD_UNCHANGED);
    if (dp.empty() || dp.type() != CV_16UC1) {
      dbg["depth_pro2"] = {{"ok", false}, {"why", "decode"}};
      return d435;
    }
    dbg["depth_pro2"] = {{"ok", true}, {"scale", r.value("scale", 1.0)}, {"ms", r.value("ms", 0.0)}, {"model", r.value("model", std::string())}};
    return dp;
  }

  // around=true: 로봇 둘레 전체(반경 0.15~1.8 m, 차체 영역 제외) — 팔 joint1 스캔용
  std::vector<Item> detect_trash_depth(const factrio_interfaces::msg::RgbdFrame::SharedPtr & f, json & dbg, bool classify,
    std::string & why, bool around = false, std::vector<PanoCand> * cands = nullptr, cv::Mat * color_out = nullptr)
  {
    std::vector<Item> out;
    if (!f) {why = "no /rgbd/frame"; return out;}
    cv::Mat color = decode(f->color.data, cv::IMREAD_COLOR);
    cv::Mat depth = decode(f->depth.data, cv::IMREAD_UNCHANGED);
    if (color.empty()) {why = "color decode failed"; return out;}
    depth = maybe_depth_pro2(f, depth, dbg);
    if (depth.empty()) {why = "decode failed"; return out;}
    if (depth.type() != CV_16UC1 || cv::countNonZero(depth) < static_cast<int>(depth.total() / 20)) {why = "depth empty"; return out;}
    const std::string frame = f->camera_info.header.frame_id.empty() ? "camera_color_optical_frame" : f->camera_info.header.frame_id;
    auto T = tf_to_base(frame);
    if (!T) {why = "no tf " + frame; return out;}
    const double sx = static_cast<double>(depth.cols) / color.cols;
    const auto & K = f->camera_info.k;
    const double fx = K[0] * sx, fy = K[4] * sx, cx = K[2] * sx, cy = K[5] * sx;
    if (fx <= 0) {why = "no intrinsics"; return out;}
    // 3 cm 칸에 점을 모은다
    const double cr = 0.03;
    struct Cell {int n{0}; double sx{0}, sy{0}, zmax{0}; int u0{1 << 20}, v0{1 << 20}, u1{-1}, v1{-1};};
    std::map<std::pair<int, int>, Cell> cells;
    // 12-08: 그리퍼 손가락 마스킹 + 깊이 최솟값 제외. 파노라마 먼 단(사용자가 고른 자세)에서 열린 손가락이 화면 아래
    // 가운데에 늘 찍혀 후보 대부분이 손가락·그림자였다. 손가락은 카메라에서 수 cm라 Depth Pro 2가 아주 가깝게 채우므로
    // 카메라 기준 pano_min_depth_m보다 가까운 값은 버리고, 손가락 자리(finger_mask_*, 화면 비율)도 뺀다.
    const int mv0 = static_cast<int>(depth.rows * finger_mask_v0_), mu0 = static_cast<int>(depth.cols * finger_mask_u0_),
      mu1 = static_cast<int>(depth.cols * finger_mask_u1_);
    const uint16_t near_mm = static_cast<uint16_t>(std::max(0.0, pano_min_depth_m_) * 1000.0);
    int masked = 0, too_near = 0;
    for (int v = 0; v < depth.rows; v += 1) {
      for (int u = 0; u < depth.cols; u += 1) {
        const uint16_t mm = depth.at<uint16_t>(v, u);
        if (mm == 0 || mm > 2000) {continue;}
        if (v >= mv0 && u >= mu0 && u <= mu1) {++masked; continue;}
        if (mm < near_mm) {++too_near; continue;}
        const double z = mm / 1000.0;
        const tf2::Vector3 pb = (*T) * tf2::Vector3((u - cx) / fx * z, (v - cy) / fy * z, z);
        if (around) {
          const double rr = std::hypot(pb.x(), pb.y());
          const bool in_robot = pb.x() > -0.23 && pb.x() < 0.185 && std::abs(pb.y()) < 0.175;
          if (pb.z() < 0.015 || pb.z() > 0.30 || rr < 0.15 || rr > 1.8 || in_robot) {continue;}
        } else if (pb.z() < 0.015 || pb.z() > 0.30 || pb.x() < 0.12 || pb.x() > 1.8 || std::abs(pb.y()) > 1.2) {continue;}
        auto & c = cells[{static_cast<int>(std::floor(pb.x() / cr)), static_cast<int>(std::floor(pb.y() / cr))}];
        ++c.n;
        c.sx += pb.x();
        c.sy += pb.y();
        c.zmax = std::max(c.zmax, pb.z());
        const int uc = static_cast<int>(u / sx), vc = static_cast<int>(v / sx);
        c.u0 = std::min(c.u0, uc); c.v0 = std::min(c.v0, vc); c.u1 = std::max(c.u1, uc); c.v1 = std::max(c.v1, vc);
      }
    }
    // 이웃 칸을 이어 덩어리로
    std::map<std::pair<int, int>, int> label;
    int nl = 0;
    json clusters = json::array();
    const Pose p = pose();
    for (auto & [key, c0] : cells) {
      if (c0.n < 2 || label.count(key)) {continue;}
      std::vector<std::pair<int, int>> stack{key}, members;
      label[key] = ++nl;
      while (!stack.empty()) {
        auto k = stack.back();
        stack.pop_back();
        members.push_back(k);
        for (int di = -1; di <= 1; ++di) {
          for (int dj = -1; dj <= 1; ++dj) {
            std::pair<int, int> nk{k.first + di, k.second + dj};
            auto it = cells.find(nk);
            if (it != cells.end() && it->second.n >= 2 && !label.count(nk)) {label[nk] = nl; stack.push_back(nk);}
          }
        }
      }
      int n = 0, u0 = 1 << 20, v0 = 1 << 20, u1 = -1, v1 = -1, i0 = 1 << 20, i1 = -(1 << 20), j0 = 1 << 20, j1 = -(1 << 20);
      double sx2 = 0, sy2 = 0, zmax = 0, cxx = 0, cyy = 0, cxy = 0, mx = 0, my = 0;
      for (auto & k : members) {mx += k.first; my += k.second;}
      mx /= members.size(); my /= members.size();
      for (auto & k : members) {
        const auto & c = cells[k];
        cxx += (k.first - mx) * (k.first - mx); cyy += (k.second - my) * (k.second - my); cxy += (k.first - mx) * (k.second - my);
        n += c.n; sx2 += c.sx; sy2 += c.sy; zmax = std::max(zmax, c.zmax);
        u0 = std::min(u0, c.u0); v0 = std::min(v0, c.v0); u1 = std::max(u1, c.u1); v1 = std::max(v1, c.v1);
        i0 = std::min(i0, k.first); i1 = std::max(i1, k.first); j0 = std::min(j0, k.second); j1 = std::max(j1, k.second);
      }
      const double ex = (i1 - i0 + 1) * cr, ey = (j1 - j0 + 1) * cr;
      json cj = {{"n", n}, {"ex", ex}, {"ey", ey}, {"zmax", zmax}};
      if (n < 15 || ex > 0.28 || ey > 0.28 || zmax < 0.03 || zmax > 0.25) {cj["skip"] = true; clusters.push_back(cj); continue;}
      const double bx = sx2 / n, by = sy2 / n;
      // 영상 잘라 내기(가장자리 30% 여유, 최소 64 px)
      const int w = std::max(64, static_cast<int>((u1 - u0) * 1.6)), h = std::max(64, static_cast<int>((v1 - v0) * 1.6));
      const int uc = (u0 + u1) / 2, vc = (v0 + v1) / 2;
      cv::Rect roi(std::max(0, uc - w / 2), std::max(0, vc - h / 2), 0, 0);
      roi.width = std::min(w, color.cols - roi.x);
      roi.height = std::min(h, color.rows - roi.y);
      std::vector<uchar> jpg;
      cv::imencode(".jpg", color(roi), jpg, {cv::IMWRITE_JPEG_QUALITY, 90});
      if (cands) {                                       // 파노라마: 판정은 나중에 후보마다 한 번
        PanoCand pc;
        pc.it.kind = "object";
        pc.it.x = p.x + std::cos(p.yaw) * bx - std::sin(p.yaw) * by;
        pc.it.y = p.y + std::sin(p.yaw) * bx + std::cos(p.yaw) * by;
        pc.it.height = zmax;
        pc.it.lying = zmax < 0.075;
        pc.it.axis = p.yaw + 0.5 * std::atan2(2 * cxy, cxx - cyy);
        pc.jpg = jpg;
        pc.roi = roi;
        pc.center_off = std::min(1.0, std::abs(uc - color.cols / 2.0) / (color.cols / 2.0));
        cands->push_back(std::move(pc));
      }
      json r;
      std::string kind = classify ? "none" : "object";
      if (classify && http("/v1/classify", json{{"jpeg_b64", b64(jpg)}}, r, 90)) {kind = valid_kind(r.value("kind", std::string("none")));}
      cj["kind"] = kind;
      if (r.is_object() && r.contains("bbox")) {cj["bbox"] = r["bbox"];}
      cj["scores"] = r.is_object() ? r.value("scores", json::object()) : json::object();   // 판정 안 했으면 r은 null
      cj["base"] = {bx, by};
      // VLM bbox 중심 화소 둘레 깊이 중앙값으로 투영해 덩어리 무게중심 대신 쓴다(옆 물체·그림자가 섞인 덩어리 보정).
      double ox = bx, oy = by;
      cv::Point2d bp;
      if (kind != "none" && bbox_px(r, roi, bp, false)) {
        const int ud = static_cast<int>(bp.x * sx), vd = static_cast<int>(bp.y * sx), rad = 3;
        std::vector<uint16_t> win;
        for (int v = std::max(0, vd - rad); v <= std::min(depth.rows - 1, vd + rad); ++v) {
          for (int u = std::max(0, ud - rad); u <= std::min(depth.cols - 1, ud + rad); ++u) {
            const uint16_t mm = depth.at<uint16_t>(v, u);
            if (mm > 0 && mm <= 2000) {win.push_back(mm);}
          }
        }
        if (win.size() >= 5) {
          std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
          const double z = win[win.size() / 2] / 1000.0;
          const tf2::Vector3 pb = (*T) * tf2::Vector3((ud - cx) / fx * z, (vd - cy) / fy * z, z);
          if (std::hypot(pb.x() - bx, pb.y() - by) < bbox_max_shift_m_) {ox = pb.x(); oy = pb.y(); cj["bbox_base"] = {ox, oy};}
        }
      }
      clusters.push_back(cj);
      if (kind == "none") {continue;}
      Item it;
      it.kind = kind;
      it.x = p.x + std::cos(p.yaw) * ox - std::sin(p.yaw) * oy;
      it.y = p.y + std::sin(p.yaw) * ox + std::cos(p.yaw) * oy;
      it.height = zmax;
      it.lying = zmax < 0.075;
      it.axis = p.yaw + 0.5 * std::atan2(2 * cxy, cxx - cyy);      // 덩어리 칸 분포의 긴 축(base → 오도메트리)
      out.push_back(it);
    }
    dbg["clusters"] = clusters;
    if (color_out) {*color_out = color;}
    return out;
  }

  // 차체 Pi 카메라에서 AprilTag 30·31·32 → 오도메트리 위치
  std::map<int, std::pair<double, double>> detect_tags(json & dbg)
  {
    std::map<int, std::pair<double, double>> out;
    sensor_msgs::msg::CompressedImage::SharedPtr img;
    sensor_msgs::msg::CameraInfo::SharedPtr info;
    {
      std::lock_guard<std::mutex> l(mu_);
      img = body_;
      info = binfo_;
    }
    if (!img || !info) {dbg["error"] = "no body cam"; return out;}
    cv::Mat gray = decode(img->data, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {return out;}
    return tags_in(gray, *info, info->header.frame_id.empty() ? "pi_camera_optical_frame" : info->header.frame_id, dbg);
  }

  // 손목 D435 컬러로 수거함 태그 찾기(파노라마: 팔을 돌리니 차체 카메라 대신 손목 카메라로 둘레를 본다)
  std::map<int, std::pair<double, double>> detect_tags_wrist(const factrio_interfaces::msg::RgbdFrame::SharedPtr & f, json & dbg)
  {
    if (!f) {return {};}
    cv::Mat gray = decode(f->color.data, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {return {};}
    const auto & ci = f->camera_info;
    return tags_in(gray, ci, ci.header.frame_id.empty() ? "camera_color_optical_frame" : ci.header.frame_id, dbg);
  }

  // 흑백 영상에서 AprilTag 36h11 30·31·32 → 수거함 위치(오도메트리)
  std::map<int, std::pair<double, double>> tags_in(const cv::Mat & gray, const sensor_msgs::msg::CameraInfo & cinfo,
    const std::string & frame, json & dbg)
  {
    std::map<int, std::pair<double, double>> out;
    const sensor_msgs::msg::CameraInfo * info = &cinfo;
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
#if FACTRIO_ARUCO_DETECTOR
    static cv::aruco::ArucoDetector det(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11));
    det.detectMarkers(gray, corners, ids);
#else
    static const auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::aruco::detectMarkers(gray, dict, corners, ids);
#endif
    auto T = tf_to_base(frame);
    if (!T) {return out;}
    // 내부 파라미터 해상도가 영상과 다르면(정렬 깊이 기준 camera_info 등) 비율을 맞춘다
    const double sx = info->width > 0 ? static_cast<double>(gray.cols) / info->width : 1.0;
    const double sy = info->height > 0 ? static_cast<double>(gray.rows) / info->height : 1.0;
    cv::Mat K = (cv::Mat_<double>(3, 3) << info->k[0] * sx, 0, info->k[2] * sx, 0, info->k[4] * sy, info->k[5] * sy, 0, 0, 1);
    cv::Mat D = cv::Mat(info->d).clone();
    const float s = static_cast<float>(tag_m_ / 2);
    std::vector<cv::Point3f> obj{{-s, s, 0}, {s, s, 0}, {s, -s, 0}, {-s, -s, 0}};
    const Pose p = pose();
    json seen = json::array();
    for (size_t k = 0; k < ids.size(); ++k) {
      seen.push_back(ids[k]);
      if (ids[k] < 30 || ids[k] > 32) {continue;}
      cv::Vec3d rv, tv;
      if (!cv::solvePnP(obj, corners[k], K, D.empty() ? cv::Mat() : D, rv, tv, false, cv::SOLVEPNP_IPPE_SQUARE)) {continue;}
      // 거리 보정: 트윈 정답 대비 태그를 3.4~5.4% 멀게 잰다(12-07 tag_calib, 방향은 0.1° 안). 카메라 → 태그 벡터에 곱한다
      const double ks = tag_range_scale_;
      const tf2::Vector3 pb = (*T) * tf2::Vector3(ks * tv[0], ks * tv[1], ks * tv[2]);
      out[ids[k]] = {p.x + std::cos(p.yaw) * pb.x() - std::sin(p.yaw) * pb.y(), p.y + std::sin(p.yaw) * pb.x() + std::cos(p.yaw) * pb.y()};
      // 태그 법선(카메라 쪽 = 수거함 입구 쪽, 수거함 안쪽 뒷벽 태그) → 오도메트리 수평 방향. 여러 번 본 것을 합친다
      {
        cv::Mat R;
        cv::Rodrigues(rv, R);
        const tf2::Vector3 nb = T->getBasis() * tf2::Vector3(R.at<double>(0, 2), R.at<double>(1, 2), R.at<double>(2, 2));
        double nx = std::cos(p.yaw) * nb.x() - std::sin(p.yaw) * nb.y(), ny = std::sin(p.yaw) * nb.x() + std::cos(p.yaw) * nb.y();
        // 부호는 규약에 기대지 않는다: 태그를 본 카메라 쪽이 입구 쪽이다. 법선이 태그→카메라 방향과 반대면 뒤집는다
        // (트윈: 규약대로 쓴 법선이 벽 쪽을 가리켜 정면 사전 자세가 벽 너머 치명 칸에 잡혔다)
        {
          const tf2::Vector3 cb = T->getOrigin();     // 카메라 위치(base_link)
          const double cx = p.x + std::cos(p.yaw) * cb.x() - std::sin(p.yaw) * cb.y(), cy = p.y + std::sin(p.yaw) * cb.x() + std::cos(p.yaw) * cb.y();
          const auto & tp = out[ids[k]];
          if (nx * (cx - tp.first) + ny * (cy - tp.second) < 0) {nx = -nx; ny = -ny;}
        }
        const double h = std::hypot(nx, ny);
        if (h > 0.3) {auto & acc = bin_n_[ids[k]]; acc.first += nx / h; acc.second += ny / h;}
      }
    }
    dbg["tags_seen"] = seen;
    return out;
  }

  // ---------------------------------------------------------------- 팔(PA18, develop arm_ik 닫힌 형식 IK)
  factrio_brain_mission::safety::Check chk(bool grasp) const
  {
    auto c = grasp ? factrio_brain_mission::safety::grasp() : factrio_brain_mission::safety::transit();
    c.cam_box = cam_box_check_;
    return c;
  }

  // 팔 한 구간 실행. arm_profile:
  //   linear       : 이전 방식. 끝점 하나(위치만) → JointTrajectoryController가 등속 직선 보간, 고정 대기 dur + 0.4 s.
  //                  dur = max(호출한 쪽 최소 시간, 이동량 / arm_max_vel)
  //   quintic      : 거리 비례 5차 곡선(양 끝 속도·가속도 0). T = max(0.5, 1.875·이동량/v, √(5.77·이동량/a)), 최고속도 v = arm_max_vel
  //   quintic_fast : 같은 곡선, 최고속도 arm_fast_vel
  //   5차 곡선은 측정 관절이 목표 settle_tol 안에 들어오면(최대 T + 1 s) 다음으로 넘어간다.
  // 반환: 계획 시간·실제 걸린 시간·도착 시간(settle)·궤적 추종 최대 오차·도착 오차
  json arm_segment(const factrio_brain_mission::safety::J & from, const factrio_brain_mission::safety::J & to, double min_s,
    const std::string & tag, double target_s = -1)
  {
    namespace sf = factrio_brain_mission::safety;
    const std::string prof = arm_profile_;
    const double d = sf::max_abs_diff(from, to);
    const bool lin = prof == "linear";
    const double v = prof == "quintic_fast" ? arm_fast_vel_ : arm_vel_;
    // target_s > 0(집기 구간): 그 시간에 맞추되 집기 속도·가속도 상한(grasp_max_*)을 넘지 않게만 늘린다
    const double T = lin ? std::max(min_s, d / arm_vel_) : target_s > 0 ?
      std::max({target_s, 1.875 * d / grasp_vel_cap_, std::sqrt((10.0 / std::sqrt(3.0)) * d / grasp_acc_cap_)}) :
      std::max({0.5, 1.875 * d / v, std::sqrt((10.0 / std::sqrt(3.0)) * d / arm_acc_)});
    char buf[200];
    std::snprintf(buf, sizeof(buf), "[%.3f, %.3f, %.3f, %.3f] in %.2f s (%s)%s", to[0], to[1], to[2], to[3], T, prof.c_str(), tag.c_str());
    event("ARM", std::string(dry_run_ ? "dry_run " : "") + buf);
    json m = {{"profile", prof}, {"travel_rad", d}, {"planned_s", T}};
    if (dry_run_) {return m;}
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    if (lin) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions.assign(to.begin(), to.end());
      pt.time_from_start = rclcpp::Duration::from_seconds(T);
      t.points.push_back(pt);
    } else {
      for (const auto & [pose, tt] : {std::pair{from, 0.0}, std::pair{to, T}}) {
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        pt.positions.assign(pose.begin(), pose.end());
        pt.velocities.assign(4, 0.0);
        pt.accelerations.assign(4, 0.0);
        pt.time_from_start = rclcpp::Duration::from_seconds(tt);
        t.points.push_back(pt);
      }
    }
    const auto t0 = mnow();
    arm_pub_->publish(t);
    double track = 0, settle = -1, e = 1e9, tt = 0;
    for (;;) {
      msleep(20ms);
      tt = std::chrono::duration<double>(mnow() - t0).count();
      sf::J q;
      {
        std::lock_guard<std::mutex> l(mu_);
        q = {q_[0], q_[1], q_[2], q_[3]};
      }
      const double u = std::clamp(tt / T, 0.0, 1.0);
      const double sfrac = lin ? u : u * u * u * (10 - 15 * u + 6 * u * u);
      double dev = 0;
      e = 0;
      for (int k = 0; k < 4; ++k) {
        dev = std::max(dev, std::abs(q[k] - (from[k] + (to[k] - from[k]) * sfrac)));
        e = std::max(e, std::abs(q[k] - to[k]));
      }
      track = std::max(track, dev);
      if (settle < 0 && e < settle_tol_) {settle = tt;}
      if (cancel_) {break;}
      if (lin ? tt >= T + 0.4 : ((tt >= T && e < settle_tol_) || tt >= T + 1.0)) {break;}
    }
    m["wall_s"] = std::round(tt * 1000) / 1000;
    m["settle_s"] = settle < 0 ? json() : json(std::round(settle * 1000) / 1000);
    m["max_track_err_rad"] = std::round(track * 10000) / 10000;
    m["final_err_rad"] = std::round(e * 10000) / 10000;
    return m;
  }

  // 보내기 전에 지금 자세 → 목표 직선 경로를 간격 검사(safety::safe_segment)한다. st(접힌 자세)에서 나갈 때는
  // st_exit 자세를 거친다. 검사를 통과 못 하면 아무것도 보내지 않고 ARM_BLOCKED(dry_run에서도 검사).
  // grasp=true: 바닥 물체를 쥐려 내려가는/들어 올리는 구간(IK 손끝 1.5 cm 이상).
  bool arm_to(const factrio_brain_mission::Joints & q, double min_s = 1.0, bool grasp = false, double target_s = -1)
  {
    namespace sf = factrio_brain_mission::safety;
    sf::J from;
    {
      std::lock_guard<std::mutex> l(mu_);
      from = have_q_ ? sf::J{q_[0], q_[1], q_[2], q_[3]} : arm_ref_;
    }
    const sf::J target{q[0], q[1], q[2], q[3]};
    std::vector<sf::J> lead;                                       // st에서 나갈 때 먼저 거치는 자세
    // st(접힌 자세)에서 나갈 때는 st_exit를 거친다. joint1은 상관없이 joint2~4만 st 근처(0.12 rad)면 접힌 것으로 본다
    // (실물 12-08: joint1 -0.077, joint4 +0.066 어긋난 접힌 자세를 at_rest(0.045)가 못 알아봐 lk로 곧장 가려다 ARM_BLOCKED).
    // st_exit는 지금 joint1 방향 그대로(몸을 돌리며 빠져나오지 않게).
    const bool folded = std::abs(from[1] - sf::kRest[1]) < 0.12 && std::abs(from[2] - sf::kRest[2]) < 0.12 &&
      std::abs(from[3] - sf::kRest[3]) < 0.12;
    if (folded && sf::max_abs_diff(target, sf::kRest) > 0.045) {
      lead.push_back({from[0], sf::kStExit[1], sf::kStExit[2], sf::kStExit[3]});
    }
    const sf::J start = lead.empty() ? from : lead.back();
    if (!lead.empty() && !sf::safe_segment(from, lead.back(), chk(false))) {event("ARM_BLOCKED", "st exit path fails clearance; not sent"); return false;}
    // 집기 자세에서 빠져나오기: 바닥 물체를 집으려고 집기 기준(손끝 1.5 cm)으로 내려간 자세는 이동 기준(손가락 끝 2.8 cm)을
    // 이미 넘어 있어, 이동 기준으로 검사하면 어디로 가든 첫 칸에서 막혀 팔이 갇혔다(트윈 분리수거 7번 실패). 들어간 기준으로 나온다.
    // 12-08 실물: 낮은 손 기울기(0.8~0.9)로 쥐면 손끝이 바닥 쪽으로 1 mm쯤 더 눌려 출발 자세가 집기 검사(1.5 cm)에서도
    // 탈락해 들기가 ARM_BLOCKED였다(종이팩은 쥐었는데). 빠져나오는 출발 자세만 손끝 0.5 cm 기준으로 본다.
    auto leave_relaxed = chk(true);
    leave_relaxed.min_tip_z = 0.005;
    const bool from_grasp_zone = !sf::pose_clear(start, chk(false)) &&
      (sf::pose_clear(start, chk(true)) || sf::pose_clear(start, leave_relaxed));
    const auto leave_check = from_grasp_zone ? leave_relaxed : chk(false);
    // 곧장 가는 경로가 안 되면 안전한 중간 자세(lk, 운반 자세)를 하나 거친다
    const auto last_check = from_grasp_zone ? leave_relaxed : (grasp ? chk(true) : chk(false));
    std::vector<sf::J> route = lead;
    if (sf::safe_segment(start, target, last_check)) {
      route.push_back(target);
    } else {
      // 경유 후보: 지금 joint1을 유지한 채 손끝을 들어 올린 자세 → 같은 방향 lk → 같은 방향 운반 자세 → 정면 lk·운반
      std::vector<sf::J> vias;
      {
        double pit = 0;
        const auto e = ik_.forward({start[0], start[1], start[2], start[3]}, &pit);
        if (auto u = ik_any(e[0], e[1], std::max(e[2] + 0.10, 0.18), {0.9, 0.6, 1.2, 0.3})) {vias.push_back({(*u)[0], (*u)[1], (*u)[2], (*u)[3]});}
      }
      vias.push_back({target[0], sf::kLook[1], sf::kLook[2], sf::kLook[3]});
      vias.push_back({start[0], sf::kLook[1], sf::kLook[2], sf::kLook[3]});
      if (auto c = ik_any(-0.08 + 0.20 * std::cos(start[0]), 0.20 * std::sin(start[0]), 0.26, {0.6, 0.3, 0.9})) {
        vias.push_back({(*c)[0], (*c)[1], (*c)[2], (*c)[3]});
      }
      vias.push_back(sf::kLook);
      if (auto c = ik_any(0.12, 0.0, 0.26, {0.6, 0.3, 0.9})) {vias.push_back({(*c)[0], (*c)[1], (*c)[2], (*c)[3]});}
      bool found = false;
      for (const auto & v : vias) {
        if (sf::safe_segment(start, v, leave_check) && sf::safe_segment(v, target, grasp ? chk(true) : chk(false))) {
          route.push_back(v);
          route.push_back(target);
          found = true;
          break;
        }
      }
      if (!found) {
        char b[200];
        std::snprintf(b, sizeof(b), "[%.3f, %.3f, %.3f, %.3f] -> [%.3f, %.3f, %.3f, %.3f] fails camera/floor clearance (also via lk/carry); not sent",
          start[0], start[1], start[2], start[3], target[0], target[1], target[2], target[3]);
        event("ARM_BLOCKED", b);
        return false;
      }
    }
    sf::J prev = from;
    prev = from;
    for (const auto & wp : route) {
      const json m = arm_segment(prev, wp, min_s, &wp == &route.back() ? "" : " (via)", &wp == &route.back() ? target_s : -1);
      arm_log_.push_back(m);
      prev = wp;
    }
    arm_ref_ = target;
    if (dry_run_) {return true;}
    std::lock_guard<std::mutex> l(mu_);
    for (int k = 0; k < 4; ++k) {if (std::abs(q_[k] - q[k]) > 0.15) {return false;}}
    return true;
  }

  // 손끝(end_effector_link)을 base_link 점으로. 자세(pitch)는 후보를 차례로 시도
  std::optional<factrio_brain_mission::Joints> ik_any(double x, double y, double z, const std::vector<double> & pitches)
  {
    for (double pt : pitches) {
      auto q = ik_.inverse({x, y, z}, pt);
      if (q && ik_.margin(*q) > 0.05) {return q;}
    }
    return std::nullopt;
  }

  // 그리퍼를 천천히 닫으며 접촉(토크)을 본다: 실제 위치가 명령보다 grip_contact_lag 이상 뒤처진 채 0.15 s 멈추면 잡은 것.
  // 잡으면 그 위치에서 grip_squeeze만 더 조이는 목표로 바꿔 끝까지(−0.0084) 세게 누르지 않는다.
  // 하드웨어의 그리퍼 전류(gripper_feedback/current_raw)는 지금 브링업에서 토픽으로 나오지 않아 위치 멈춤으로 대신한다.
  struct GripResult {bool holding{false}; bool contact{false}; double contact_pos{NAN}; double final_pos{NAN}; double t_contact{NAN};};
  GripResult gripper_close_gentle()
  {
    GripResult g;
    event("GRIPPER", std::string(dry_run_ ? "dry_run " : "") + "gentle close");
    if (dry_run_) {g.holding = true; return g;}
    double start;
    {
      std::lock_guard<std::mutex> l(mu_);
      start = grip_q_;
    }
    const double target = grip_closed_, T = grip_close_s_;
    auto send = [&](double pos, double dur) {
        trajectory_msgs::msg::JointTrajectory t;
        t.joint_names = {"gripper_left_joint"};
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        pt.positions = {std::clamp(pos, grip_closed_, grip_open_)};
        pt.time_from_start = rclcpp::Duration::from_seconds(dur);
        t.points.push_back(pt);
        grip_pub_->publish(t);
      };
    send(target, T);
    const auto t0 = mnow();
    std::deque<std::pair<double, double>> win;
    double pos = start;
    for (;;) {
      msleep(20ms);
      const double tt = std::chrono::duration<double>(mnow() - t0).count();
      {
        std::lock_guard<std::mutex> l(mu_);
        pos = grip_q_;
      }
      const double cmd = start + (target - start) * std::min(1.0, tt / T);
      win.emplace_back(tt, pos);
      while (!win.empty() && tt - win.front().first > 0.15) {win.pop_front();}
      double lo = 1e9, hi = -1e9;
      for (auto & w : win) {lo = std::min(lo, w.second); hi = std::max(hi, w.second);}
      const bool still = tt > 0.3 && win.size() >= 4 && hi - lo < 0.0005;
      // 실물 12-08: 손가락이 바닥에 눌려 0.3 s 동안 전혀 안 움직였는데 접촉으로 봤다 → 3 mm 이상 닫힌 뒤 멈춰야 접촉
      if (still && start - pos >= 0.003 && pos - cmd > grip_contact_lag_ && pos > grip_closed_ + hold_margin_) {
        g.contact = true;
        g.contact_pos = pos;
        g.t_contact = tt;
        break;
      }
      if (tt > T && (pos < target + 0.0015 || (still && tt > T + 0.3))) {break;}
      if (tt > T + 2.0 || cancel_) {break;}
    }
    if (g.contact) {
      send(g.contact_pos, 0.2);                                 // 접촉 위치에서 바로 멈춘다(찌그러짐 방지)
      msleep(400ms);
    }
    {
      std::lock_guard<std::mutex> l(mu_);
      g.final_pos = grip_q_;
    }
    g.holding = (g.contact || g.final_pos > grip_closed_ + hold_margin_) && start - g.final_pos >= 0.003;
    char b[160];
    std::snprintf(b, sizeof(b), "contact=%d at %.4f m (%.2f s), final %.4f m, holding=%d", g.contact ? 1 : 0, g.contact_pos, g.t_contact,
      g.final_pos, g.holding ? 1 : 0);
    event("GRIPPER", b);
    return g;
  }

  double gripper(double pos, double dur = 0.9)
  {
    event("GRIPPER", std::string(dry_run_ ? "dry_run " : "") + std::to_string(pos).substr(0, 7));
    if (dry_run_) {return pos;}
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {pos};
    pt.time_from_start = rclcpp::Duration::from_seconds(dur);
    t.points.push_back(pt);
    grip_pub_->publish(t);
    msleep(std::chrono::duration<double>(dur + 0.5));
    std::lock_guard<std::mutex> l(mu_);
    return grip_q_;
  }

  // 넣은 뒤·주행 중 자세: lk(손목 카메라가 앞 바닥을 봄, MoveIt 간격 40 mm). 접기(st)는 검증된 st 명령으로만 한다.
  bool travel() {const auto & k = factrio_brain_mission::safety::kLook; return arm_to({k[0], k[1], k[2], k[3]}, 2.0);}
  bool carry(bool from_grasp = false) {auto q = ik_any(0.12, 0.0, 0.26, {0.6, 0.3, 0.9}); return q && arm_to(*q, 1.2, from_grasp);}
  bool look() {auto q = ik_any(0.16, 0.0, 0.26, {1.1, 0.9, 1.3}); return q && arm_to(*q, 1.2);}

  // 오도메트리로 곧게 dist만큼(앞이 막히면 멈춤)
  bool drive_straight(double dist, double v = 0.05)
  {
    if (dry_run_ || std::abs(dist) < 0.01) {return true;}
    const Pose p0 = pose();
    const auto t0 = mnow();
    double best = 0;
    auto t_prog = mnow();
    while (!cancel_ && mnow() - t0 < 15s) {
      if (!odom_fresh()) {stop_base(); event("NAV_ERROR", "odometry stale; stopping"); return false;}
      const Pose q = pose();
      const double moved = std::hypot(q.x - p0.x, q.y - p0.y);
      if (moved > best + 0.005) {best = moved; t_prog = mnow();}
      else if (mnow() - t_prog > std::chrono::duration<double>(nav_stuck_s_)) {
        stop_base();
        event("NAV_STUCK", "straight drive not moving (" + std::to_string(moved).substr(0, 5) + " m of " + std::to_string(dist).substr(0, 5) + ")");
        return false;
      }
      if (moved >= std::abs(dist) - 0.005) {break;}
      if (dist > 0 && front_blocked(0.02)) {break;}
      twist(dist > 0 ? v : -v, 0);
      msleep(50ms);
    }
    stop_base();
    return !cancel_;
  }

  // 차체 앞 ±10° 라이다 최소 거리에서 앞 모서리(0.125)를 뺀 값
  double front_gap()
  {
    sensor_msgs::msg::LaserScan::SharedPtr s;
    {
      std::lock_guard<std::mutex> l(mu_);
      s = scan_;
    }
    double best = 9;
    if (!s) {return best;}
    for (size_t k = 0; k < s->ranges.size(); ++k) {
      const double r = s->ranges[k], a = s->angle_min + k * s->angle_increment;
      if (std::isfinite(r) && r > 0.12 && std::abs(wrap(a)) < 0.18) {best = std::min(best, -0.036 + r * std::cos(a) - 0.125);}
    }
    return best;
  }

  // ---------------------------------------------------------------- 집기 RAG·SmolVLA
  static int tag_for(const std::string & k) {return k == "bottle" ? 31 : k == "carton" ? 32 : 30;}

  // 집기 에피소드 한 건(시도·성공·투입) → RAG 기록
  json grasp_record(const Item & it, int attempt, const std::string & result, int64_t t0, int64_t t1, int estops, const json & extra)
  {
    const Pose p = pose();
    json r = {
      {"episode_id", run_id_ + "-i" + std::to_string(it.id) + (result == "PLACED_IN_BIN" || result == "PLACE_FAILED" ? std::string("-place") :
        "-a" + std::to_string(attempt))},
      {"run_id", run_id_}, {"timestamp", iso_now()}, {"instruction", instruction_}, {"target_kind", it.kind},
      {"pose_type", it.lying ? "lying" : "upright"}, {"axis_deg", it.axis * 180.0 / M_PI}, {"height_m", it.height},
      {"item_odom_xy", {it.x, it.y}}, {"odom_pose", {{"x", p.x}, {"y", p.y}, {"yaw", p.yaw}}},
      {"arm_mode", arm_mode_}, {"matched_bin_tag", tag_for(it.kind)}, {"grasp_result", result}, {"attempts", attempt},
      {"estops", estops}, {"bag_uri", bag_.running() ? bag_.dir() : std::string()}, {"grasp_window_ns", {t0, t1}},
      {"wrist_image_path", ""}, {"dry_run", dry_run_}, {"source", it.injected ? "test_inject" : "sensor"}};
    for (auto & [k, v] : extra.items()) {r[k] = v;}
    return r;
  }

  void rag_add(json r)
  {
    if (!rag_.is_open()) {return;}
    const std::string id = r.value("episode_id", std::string());
    const std::string kf = rag_.keyframe_path(id);
    if (save_wrist_jpeg(kf)) {r["wrist_image_path"] = kf;}
    std::string err;
    if (rag_.add(r, &err)) {
      event("RAG_INDEXED", id + " " + r.value("grasp_result", std::string()) + " (total " + std::to_string(rag_.count()) + ")");
    } else {
      event("RAG_ERROR", id + ": " + err);
    }
    if (rag_ingest_) {
      json resp;
      if (!http("/v1/rag/ingest", r, resp, 5, true)) {RCLCPP_WARN(get_logger(), "RAG ingest to brain server failed (kept locally)");}
    }
  }

  // 과거 비슷한 집기 성공 사례(PC 두뇌 /v1/rag/retrieve). 없거나 실패하면 null.
  json rag_hints(const Item & it)
  {
    json r;
    if (!http("/v1/rag/retrieve", json{{"kind", it.kind}, {"pose_type", it.lying ? "lying" : "upright"},
        {"result", "PICK_SUCCESS"}, {"k", 3}, {"include_dry_run", dry_run_}}, r, 4, true))      // 실제 모드는 시험 기록 제외
    {
      return json();
    }
    json ids = json::array();
    for (auto & c : r.value("cases", json::array())) {ids.push_back(c.value("episode_id", std::string()));}
    if (ids.empty()) {return json();}
    return {{"ids", ids}, {"prompt", r.value("prompt", std::string())}};
  }

  // SmolVLA 집기: factrio_vla의 vla_policy_node에 /vla/start(과제 문장)를 보내고 /vla/status가 끝날 때까지 기다린다.
  // vla_policy_node는 autostart:=false return_to_start:=false 로 띄워 둔다. dry_run이면 보내지 않는다.
  bool smolvla_grasp(const std::string & kind, json & info)
  {
    const std::string task = kind_task(kind);
    if (dry_run_) {
      event("SMOLVLA", "dry_run: would publish /vla/start \"" + task + "\"");
      info["smolvla"] = "dry_run";
      return true;
    }
    const double t0 = now_s();
    std_msgs::msg::String m;
    m.data = task;
    vla_start_pub_->publish(m);
    event("SMOLVLA", "start \"" + task + "\"");
    while (!cancel_ && now_s() - t0 < vla_timeout_s_) {
      std::string st;
      double ts;
      {
        std::lock_guard<std::mutex> l(mu_);
        st = vla_status_;
        ts = vla_status_t_;
      }
      if (ts > t0 && !st.empty()) {
        const json j = json::parse(st, nullptr, false);
        const std::string phase = j.is_discarded() ? std::string() : j.value("phase", std::string());
        if (phase == "done" || phase == "error" || phase == "stopped") {info["smolvla"] = j; return phase == "done";}
      }
      msleep(100ms);
    }
    vla_stop_pub_->publish(std_msgs::msg::Empty());
    info["smolvla"] = cancel_ ? "cancelled" : "timeout";
    return false;
  }

  // 손목 카메라로 다시 찾기(2번 연속 실패 뒤): 바닥 보기 자세 → 물체 방향 기준 ±35°·±70° 돌며 같은 종류를 찾는다.
  bool wrist_rescan(Item & it, json & rs)
  {
    look();
    const Pose p0 = pose();
    const double bearing = std::atan2(it.y - p0.y, it.x - p0.x);
    const std::vector<double> offs = dry_run_ ? std::vector<double>{0.0} : std::vector<double>{0.0, -0.6, 0.6, -1.2, 1.2};
    double best = 0.6;
    bool found = false;
    Item bi;
    int views = 0;
    for (double o : offs) {
      if (cancel_) {break;}
      rotate_to(bearing + o);
      msleep(600ms);
      json d;
      ++views;
      for (auto & c : detect_trash(d, true)) {
        const double dd = std::hypot(c.x - it.x, c.y - it.y);
        if (c.kind == it.kind && dd < best) {best = dd; bi = c; found = true;}
      }
      rs["mode"] = d.value("mode", std::string());
      if (found) {break;}
    }
    rs["views"] = views;
    if (found) {
      it.x = bi.x; it.y = bi.y; it.lying = bi.lying; it.axis = bi.axis; it.height = bi.height;
      rs["moved_m"] = best;
    } else if (dry_run_) {                                   // dry_run: 움직이지 않았으니 물체가 그 자리에 있다고 본다
      found = true;
      rs["dry_run_assumed"] = true;
    }
    rs["found"] = found;
    return found;
  }

  // 집기: 다가가기(누운 것은 축 방향) → 가까이 보기로 위치 다시 재기 → 맞춰 서기 → IK(또는 SmolVLA)로 쥐기 → 쥐었는지 확인.
  // 최대 max_pick_attempts번. rescan_after_failures번 연속 실패하면 손목 카메라로 다시 찾는다(두 번 못 찾으면 lost).
  // 시도마다 PICK_SUCCESS / PICK_MISSED 사건과 RAG 기록을 남긴다.
  std::string pick_item(Item & it, json & info, int & attempts, int & estops)
  {
    std::string last = "pick_failed";
    int consecutive = 0, rescans = 0, arm_blocked = 0;
    const json hints = rag_hints(it);
    if (!hints.is_null()) {
      info["rag_hints"] = hints;
      event("RAG_HINT", it.kind + ": " + hints["ids"].dump());
    }
    auto missed = [&](int att, const std::string & why, int64_t t0, const json & extra) {
        ++consecutive;
        last = why;
        event("PICK_MISSED", it.kind + " attempt " + std::to_string(att) + ": " + why);
        json ex = extra;
        ex["miss_reason"] = why;
        if (!hints.is_null()) {ex["rag_hints"] = hints["ids"];}
        rag_add(grasp_record(it, att, "PICK_MISSED", t0, now_ns(), estops, ex));
      };
    for (attempts = 1; attempts <= max_pick_attempts_ && !cancel_; ++attempts) {
      if (consecutive >= rescan_after_) {
        ++rescans;
        json rs;
        const bool found = wrist_rescan(it, rs);
        info["rescan_" + std::to_string(rescans)] = rs;
        event("WRIST_RESCAN", it.kind + (found ? " found again" : " not found") + " (rescan " + std::to_string(rescans) + ")");
        consecutive = 0;
        if (!found && rescans >= 2) {last = "lost"; break;}
      }
      const int64_t t0 = now_ns();
      event("APPROACH_TARGET", it.kind + " at (" + std::to_string(it.x).substr(0, 5) + ", " + std::to_string(it.y).substr(0, 5) +
        ") attempt " + std::to_string(attempts));
      if (sort_approach_ == "astar_side" && arm_mode_ != "smolvla" && !dry_run_) {
        // 집기 시험(pick_test)과 같은 검증된 경로: 대상 다시 재기 → A*로 장축 옆 사전 자세(직진 구간 확인) → 곧게 진입 →
        // 정밀 접근 → 사전 집기 자세 → 내려가 집기 → 들어올려 운반. (예전 분리수거는 장축 끝 한 점으로 Nav2를 보내고
        // 정면 집기를 해서 수거함·벽 앞 치명 칸 목표를 되풀이했다 — 트윈)
        json rf;
        refine_target(it, rf);
        info["refine_" + std::to_string(attempts)] = rf;
        double look_dir = 0, sd = 1.0;
        int es = 0;
        json aa;
        const bool aok = approach_astar(it, aa, look_dir, sd, es, true);
        estops += es;
        info["astar_" + std::to_string(attempts)] = aa;
        if (cancel_) {return "cancelled";}
        if (!aok) {
          const std::string nr = aa.value("nav_result", std::string());
          missed(attempts, nr == "no_path" || nr == "blocked" ? nr : "no_approach", t0, json{{"astar_why", aa.value("why", std::string())}});
          continue;
        }
        FrontObject obj;
        GraspPlan plan;
        json fine;
        const bool fok = approach_for_pick(fine, look_dir, obj, plan, "auto", std::make_pair(0.17, sd * 0.15));
        info["fine_" + std::to_string(attempts)] = fine;
        if (!fok) {travel(); missed(attempts, "fine_approach", t0, json{{"why", fine.value("why", std::string())}}); continue;}
        json extra = {{"approach", "astar_side"}, {"grasp_pitch", plan.pitch},
          {"obj_len_m", obj.length}, {"obj_w_m", obj.width}, {"obj_h_m", obj.top - obj.floor}};
        {
          char b[160];
          std::snprintf(b, sizeof(b), "%s at grasp range: length %.3f m, width %.3f m, height %.3f m (%s)", it.kind.c_str(),
            obj.length, obj.width, obj.top - obj.floor, plan.lying ? "lying" : "upright");
          event("OBJ_SIZE", b);
        }
        if (it.kind == "can" && plan.lying && obj.length > can_max_len_m_) {
          char b[200];
          std::snprintf(b, sizeof(b), "judged can, but it is lying and %.3f m long (> %.2f): a lying bottle, too long for the bin; skipping",
            obj.length, can_max_len_m_);
          event("KIND_FIX", b);
          it.kind = "bottle";
          it.lying = true;
          info["kind_fix"] = {{"from", "can"}, {"to", "bottle"}, {"length_m", obj.length}};
          travel();
          return "too_long";
        }
        gripper(grip_open_);
        if (!arm_to(plan.qp, 1.5, false, grasp_pre_s_) || !arm_to(plan.qg, 1.5, true, grasp_desc_s_)) {
          travel();
          missed(attempts, "arm_blocked", t0, extra);
          if (++arm_blocked >= 2) {last = "arm_blocked"; break;}
          continue;
        }
        arm_blocked = 0;
        const GripResult gr = gripper_close_gentle();
        extra["gripper_m"] = std::isfinite(gr.final_pos) ? json(gr.final_pos) : json();
        extra["gripper_contact"] = gr.contact;
        arm_to(plan.qp, 1.5, true, grasp_lift_s_);
        // 잡았는지 눈으로 확인: 그리퍼 위치만으로는 오인할 수 있다(트윈: 쥠으로 보고 운반했는데 캔이 바닥에 그대로).
        // 들어 올린 뒤 집던 방향을 lk로 다시 봐서, 같은 자리(6 cm)에 낮은 바닥 물체가 그대로 있으면 못 잡은 것 →
        // 그리퍼를 열고 놓친 걸로 기록해 기존 재시도(다시 찾기 → 어프로치 → 집기)로 간다.
        bool still_on_floor = false;
        if (gr.holding) {
          arm_to(look_toward(look_dir), 1.2, true);
          msleep(500ms);
          json vd;
          const FrontObject fo = front_object(vd, std::make_pair(obj.cx, obj.cy));
          still_on_floor = fo.ok && std::hypot(fo.cx - obj.cx, fo.cy - obj.cy) < 0.09 && (fo.top - fo.floor) < 0.10;
          if (fo.ok && still_on_floor) {
            const Pose pw = pose();
            it.x = pw.x + std::cos(pw.yaw) * fo.cx - std::sin(pw.yaw) * fo.cy;
            it.y = pw.y + std::sin(pw.yaw) * fo.cx + std::cos(pw.yaw) * fo.cy;
            it.lying = (fo.top - fo.floor) < 0.075;
          }
          extra["verify"] = {{"seen", fo.ok}, {"dist_m", fo.ok ? std::hypot(fo.cx - obj.cx, fo.cy - obj.cy) : -1.0},
            {"height_m", fo.ok ? fo.top - fo.floor : -1.0}, {"still_on_floor", still_on_floor}};
          event("GRASP_VERIFY", still_on_floor ? it.kind + " is still on the floor after the grasp (map updated) - not held, retrying" :
            it.kind + " is gone from the floor - held");
        }
        if (gr.holding && !still_on_floor) {carry(true);}
        if (gr.holding && !still_on_floor) {
          it.state = "held";
          holding_ = it.kind;
          refresh_floor_obs();
          event("PICK_SUCCESS", "Holding " + it.kind + " (attempt " + std::to_string(attempts) + ", A* side approach)");
          rag_add(grasp_record(it, attempts, "PICK_SUCCESS", t0, now_ns(), estops, extra));
          return "ok";
        }
        gripper(grip_open_);
        travel();
        missed(attempts, still_on_floor ? "not_held" : "pick_failed", t0, extra);
        continue;
      }
      const Pose p = pose();
      json nav;
      std::string r;
      if (it.lying) {                                  // 손가락이 지름을 가로지르게: 긴 축 끝 쪽에서 다가감
        const double ex = std::cos(it.axis), ey = std::sin(it.axis);
        const double c1x = it.x + ex * approach_m_, c1y = it.y + ey * approach_m_, c2x = it.x - ex * approach_m_, c2y = it.y - ey * approach_m_;
        // 가까운 끝부터(시도마다 번갈아). 그 끝이 경로 없음(벽·수거함 앞 치명 칸 등)이면 같은 시도에서 반대쪽 끝으로 간다
        // (예전에는 같은 끝만 되풀이해 수거함 앞 "Goal was in lethal cost"로 시도를 다 써 버렸다 — 트윈)
        bool first = std::hypot(c1x - p.x, c1y - p.y) <= std::hypot(c2x - p.x, c2y - p.y);
        if (attempts % 2 == 0) {first = !first;}
        r = navigate(first ? c1x : c2x, first ? c1y : c2y, 0.0, estops, nav);
        if (r == "no_path" && !cancel_) {
          json nav2;
          event("APPROACH_OTHER_END", it.kind + ": approach end blocked, trying the other end");
          r = navigate(first ? c2x : c1x, first ? c2y : c1y, 0.0, estops, nav2);
          nav["other_end"] = nav2;
        }
      } else {
        r = navigate(it.x, it.y, approach_m_, estops, nav);
      }
      info["nav_" + std::to_string(attempts)] = nav;
      if (r == "cancelled") {return r;}
      if (r != "ok") {missed(attempts, r, t0, json{{"nav", r}}); continue;}
      Pose q = pose();
      rotate_to(std::atan2(it.y - q.y, it.x - q.x));
      look();
      msleep(800ms);
      json d;
      auto close = detect_trash(d, false);
      q = pose();
      const double ebx = std::cos(q.yaw) * (it.x - q.x) + std::sin(q.yaw) * (it.y - q.y);
      const double eby = -std::sin(q.yaw) * (it.x - q.x) + std::cos(q.yaw) * (it.y - q.y);
      const Item * m = nullptr;
      double bd = 0.18;
      double mbx = 0, mby = 0;
      for (auto & c : close) {
        const double bx = std::cos(q.yaw) * (c.x - q.x) + std::sin(q.yaw) * (c.y - q.y);
        const double by = -std::sin(q.yaw) * (c.x - q.x) + std::cos(q.yaw) * (c.y - q.y);
        const double dd = std::hypot(bx - ebx, by - eby);
        if (dd < bd) {bd = dd; m = &c; mbx = bx; mby = by;}
      }
      if (!m && !dry_run_) {
        drive_straight(-0.12);
        info["not_there_" + std::to_string(attempts)] = true;
        missed(attempts, "not_there", t0, json{{"close_view", d.value("mode", std::string())}});
        continue;
      }
      if (m) {
        it.x = m->x;
        it.y = m->y;
        it.height = m->height;
        it.lying = m->height < 0.075;
      } else {
        mbx = ebx;
        mby = eby;
      }
      const double height = m ? m->height : it.height;
      // 물체가 손 앞(grasp_x, 0)에 오게 돌고 다가감
      rotate_to(q.yaw + std::atan2(mby, mbx));
      drive_straight(std::hypot(mbx, mby) - grasp_x_);
      const bool lying = height < 0.075;
      const double z = lying ? std::max(0.02, height * 0.5) : std::clamp(height * 0.55, 0.04, 0.09);
      const double axis_rel = wrap(it.axis - (q.yaw + std::atan2(mby, mbx)));
      json extra = {{"approach_base_xyzyaw", {grasp_x_, 0.0, z, 0.0}}, {"approach_offset_m", {mbx - grasp_x_, mby}},
        {"axis_rel_rad", axis_rel}, {"close_view_mode", d.value("mode", std::string())}};
      bool holding = false;
      if (arm_mode_ == "smolvla") {
        json vi;
        gripper(grip_open_);
        const bool done = smolvla_grasp(it.kind, vi);
        extra["smolvla"] = vi;
        extra["joint_waypoints"] = json::array();
        double gq;
        {
          std::lock_guard<std::mutex> l(mu_);
          gq = grip_q_;
        }
        holding = dry_run_ ? done : (done && gq > grip_closed_ + hold_margin_ && gq < grip_open_ - 0.0015);
      } else {
        // 손 기울기 후보마다 IK → 직전 자세(그리퍼 축을 따라 뒤로) → 잡기 경로가 간격 검사를 통과하는 첫 기울기.
        // 수평에 가까운 기울기로 선 물체를 잡으면 손목·그리퍼가 앞쪽 Pi 카메라 마운트를 지나간다(검사에서 걸러짐).
        namespace sf = factrio_brain_mission::safety;
        const std::vector<double> pitches = lying ? std::vector<double>{1.45, 1.3, 1.15, 1.0} :
          std::vector<double>{0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2};
        std::optional<factrio_brain_mission::Joints> qg, qp;
        double used_pitch = 0;
        for (double pt : pitches) {
          const double back = lying ? 0.07 : 0.06;
          auto g = ik_.inverse({grasp_x_, 0.0, z}, pt);
          auto pp = ik_.inverse({grasp_x_ - back * std::cos(pt), 0.0, z + back * std::sin(pt)}, pt);
          if (!g || !pp || ik_.margin(*g) <= 0.05 || ik_.margin(*pp) <= 0.05) {continue;}
          const sf::J jg{(*g)[0], (*g)[1], (*g)[2], (*g)[3]}, jp{(*pp)[0], (*pp)[1], (*pp)[2], (*pp)[3]};
          if (!sf::pose_clear(jp, chk(false)) || !sf::safe_segment(jp, jg, chk(true))) {continue;}
          qg = g;
          qp = pp;
          used_pitch = pt;
          break;
        }
        if (!qg || !qp) {info["ik_" + std::to_string(attempts)] = "no safe IK"; missed(attempts, "no_safe_ik", t0, extra); continue;}
        extra["grasp_pitch"] = used_pitch;
        extra["joint_waypoints"] = {std::vector<double>(qp->begin(), qp->end()), std::vector<double>(qg->begin(), qg->end())};
        gripper(grip_open_);
        if (!arm_to(*qp, 1.5) || !arm_to(*qg, 1.5, true)) {
          info["arm_blocked_" + std::to_string(attempts)] = true;
          travel();
          missed(attempts, "arm_blocked", t0, extra);
          if (++arm_blocked >= 2) {last = "arm_blocked"; break;}    // 같은 기하라 되풀이해도 같다
          continue;
        }
        arm_blocked = 0;
        const GripResult gr = gripper_close_gentle();
        holding = gr.holding;
        info["gripper_" + std::to_string(attempts)] = gr.final_pos;
        extra["gripper_m"] = std::isfinite(gr.final_pos) ? json(gr.final_pos) : json();
        extra["gripper_contact"] = gr.contact;
      }
      if (dry_run_ && ++test_fails_[it.id] <= test_fail_attempts_) {holding = false; extra["test_fail"] = true;}
      carry(true);
      if (holding && !dry_run_) {
        msleep(250ms);
        json g_verify;
        if (!still_holding(g_verify)) {
          holding = false;
          event("GHOST_HOLD_BLOCKED", it.kind + ": gripper slipped/empty after lift (" +
            std::to_string(g_verify.value("gripper_m", 0.0)).substr(0, 7) + " m) - aborting bin trip");
        } else {
          // 들어 올린 뒤 바닥 잔류 확인: 밀려서 바닥에 남아있으면 좌표를 갱신하고 허위 파지를 차단
          look();
          msleep(450ms);
          json vd;
          auto after_items = detect_trash(vd, false);
          const Pose qa = pose();
          for (const auto & c : after_items) {
            const double bx_a = std::cos(qa.yaw) * (c.x - qa.x) + std::sin(qa.yaw) * (c.y - qa.y);
            const double by_a = -std::sin(qa.yaw) * (c.x - qa.x) + std::cos(qa.yaw) * (c.y - qa.y);
            if (std::hypot(bx_a - grasp_x_, by_a) < 0.11 && c.height < 0.14) {
              it.x = c.x;
              it.y = c.y;
              it.height = c.height;
              it.lying = c.height < 0.075;
              holding = false;
              extra["ghost_hold_floor_item"] = {{"x", c.x}, {"y", c.y}, {"h", c.height}};
              event("GHOST_HOLD_BLOCKED", it.kind + " still detected on floor after lift (pushed/missed) -> updated map & retrying");
              break;
            }
          }
          if (holding) {carry(true);}
        }
      }
      if (holding) {
        it.state = "held";
        holding_ = it.kind;
        refresh_floor_obs();
        event("PICK_SUCCESS", "Holding " + it.kind + " (attempt " + std::to_string(attempts) + ")");
        if (!hints.is_null()) {extra["rag_hints"] = hints["ids"];}
        rag_add(grasp_record(it, attempts, "PICK_SUCCESS", t0, now_ns(), estops, extra));
        return "ok";
      }
      gripper(grip_open_);
      travel();
      drive_straight(-0.14);
      missed(attempts, "pick_failed", t0, extra);
    }
    attempts = std::min(attempts, max_pick_attempts_);
    return last == "lost" || last == "arm_blocked" ? last : (last == "no_path" || last == "blocked" ? last : "pick_failed");
  }

  // 들고 있는 것을 태그 수거함에 넣기: 수거함 앞(0.45 m) → 마주 보고 bin_gap까지 다가감 → IK로 수거함 위 → 놓기 → 물러나기
  std::string place_held(int tag, json & info, int & estops, const Item * held = nullptr)
  {
    const int64_t t0 = now_ns();
    if (!bins_.count(tag)) {
      json d;
      for (auto & [t, xy] : detect_tags(d)) {bins_[t] = xy;}
      if (!bins_.count(tag) && survey_mode_ == "panorama") {find_bin(tag, info);}
      if (!bins_.count(tag)) {event("BIN_TAG_NOT_FOUND", "AprilTag " + std::to_string(tag) + " not visible"); return "no_bin";}
    }
    const auto [bx, by] = bins_[tag];
    json nav;
    std::string r;
    auto dropped = [&](const char * when) {
        json g;
        if (dry_run_ || still_holding(g)) {return false;}
        event("PLACE_DROPPED", std::string("gripper closed to ") + std::to_string(g.value("gripper_m", 0.0)).substr(0, 7) +
          " m " + when + ": the object is no longer held");
        info["dropped"] = {{"when", when}, {"gripper_m", g.value("gripper_m", 0.0)}};
        holding_.clear();
        if (held) {
          for (auto & it : items_) {if (it.id == held->id) {it.state = "floor"; it.result.clear();}}
        }
        return true;
      };
    if (dropped("before going to the bin")) {return "dropped";}
    // 수거함은 정면(입구 쪽)에서 들어간다: 태그 법선 n으로 수거함 중심(태그 + 0.10 n) 앞 bin_front_m에 사전 자세 →
    // 수거함을 마주 보고, 수거함 축에서 옆으로 bin_lat_tol_m 넘게 벗어났으면 축 위로 옮겨 다시 맞춘다(최대 2번).
    // (예전에는 지금 자리에서 아무 각도로 0.45 m 앞까지 가 비스듬히 들어가 옆벽·바깥에 떨어뜨렸다 — 트윈)
    const bool have_n = bin_n_.count(tag) && std::hypot(bin_n_[tag].first, bin_n_[tag].second) > 0.5;
    double cx = bx, cy = by, nyaw = 0;
    // 지금 아는 태그 위치·법선으로 수거함 중심 c와 사전 자세 p(지도에서 벽에 너무 가까우면 근처 빈 자리로)
    const auto front_pose = [&](json & fr) -> std::optional<std::pair<double, double>> {
        const auto [tx, ty] = bins_[tag];
        nyaw = std::atan2(bin_n_[tag].second, bin_n_[tag].first);
        // 벽 방향은 수거함 중심(태그 + 정면 10 cm)에서: 태그는 실제보다 4~10 cm 멀게 잡혀 지도 끝을 넘을 때가 있다(트윈)
        if (const auto wn = wall_normal(tx + 0.10 * std::cos(nyaw), ty + 0.10 * std::sin(nyaw), nyaw, fr)) {
          if (std::abs(wrap(*wn - nyaw)) > 5 * M_PI / 180) {
            event("BIN_NORMAL", "tag " + std::to_string(tag) + " normal " + std::to_string(std::lround(nyaw * 180 / M_PI)) +
              " deg -> " + std::to_string(std::lround(*wn * 180 / M_PI)) + " deg from the wall in the map");
          }
          nyaw = *wn;
        }
        cx = tx + 0.10 * std::cos(nyaw);
        cy = ty + 0.10 * std::sin(nyaw);
        bin_front_m_ = get_parameter("bin_front_m").as_double();
        const double px = cx + bin_front_m_ * std::cos(nyaw), py = cy + bin_front_m_ * std::sin(nyaw);
        fr["pre_pose"] = {px, py};
        fr["bin_normal_deg"] = nyaw * 180 / M_PI;
        auto cp = clear_point(px, py, bin_clear_m_, 0.35, fr);
        if (cp && std::hypot(cp->first - px, cp->second - py) > 0.01) {
          event("BIN_FRONT", "pre-pose (" + std::to_string(px).substr(0, 5) + ", " + std::to_string(py).substr(0, 5) +
            ") is too close to a wall in the map; using (" + std::to_string(cp->first).substr(0, 5) + ", " +
            std::to_string(cp->second).substr(0, 5) + ")");
          fr["pre_pose_clear"] = {cp->first, cp->second};
        }
        return cp;
      };
    if (have_n && !dry_run_) {
      // 1) 다시 읽기 자리(수거함 중심에서 bin_reread_m, 앞 턱에 태그가 가리지 않는 거리)로 가서 태그를 다시 읽는다
      json rr;
      const auto [tx0, ty0] = bins_[tag];
      double ny0 = std::atan2(bin_n_[tag].second, bin_n_[tag].first);
      if (const auto wn = wall_normal(tx0 + 0.10 * std::cos(ny0), ty0 + 0.10 * std::sin(ny0), ny0, rr)) {ny0 = *wn;}
      const double rx0 = tx0 + (0.10 + bin_reread_m_) * std::cos(ny0), ry0 = ty0 + (0.10 + bin_reread_m_) * std::sin(ny0);
      auto rp = clear_point(rx0, ry0, bin_clear_m_, 0.35, rr);
      if (rp) {
        json navr;
        const std::string r0 = navigate(rp->first, rp->second, 0.0, estops, navr);
        rr["nav"] = r0;
        if (r0 == "ok") {
          rotate_to(std::atan2(ty0 - pose().y, tx0 - pose().x), 0.05);
          json rd;
          const bool seen = reread_bin_tag(tag, rd);
          rr["read"] = rd;
          event("BIN_REREAD", "tag " + std::to_string(tag) + (seen ? " re-read from " + std::to_string(bin_reread_m_).substr(0, 3) +
            " m: shifted " + std::to_string(rd.value("shift_m", 0.0)).substr(0, 5) + " m" : " not seen from the re-read pose"));
        }
      }
      info["reread_far"] = rr;
    }
    if (have_n) {
      json fr;
      auto pp = front_pose(fr);
      const double px = pp ? pp->first : cx + bin_front_m_ * std::cos(nyaw), py = pp ? pp->second : cy + bin_front_m_ * std::sin(nyaw);
      event("BIN_FRONT", "tag " + std::to_string(tag) + ": front pre-pose (" + std::to_string(px).substr(0, 5) + ", " +
        std::to_string(py).substr(0, 5) + "), facing " + std::to_string(std::lround(wrap(nyaw + M_PI) * 180 / M_PI)) + " deg");
      r = navigate(px, py, 0.0, estops, nav);
      if (r != "ok" && r != "cancelled" && !cancel_) {
        // 사전 자세로 못 가면 수거함 쪽 직선으로 0.70 m 앞까지 가서 가까이서 다시 읽는다
        event("BIN_FRONT", "pre-pose unreachable (" + r + "); approaching along the line to re-read the tag");
        json nav2;
        r = navigate(cx, cy, 0.70, estops, nav2);
        fr["fallback_nav"] = nav2;
      }
      // 가까이서 태그 다시 읽기 → 사전 자세 다시 계산 → 3 cm 넘게 바뀌면 옮긴다
      if (r == "ok" && !dry_run_) {
        json rr;
        if (reread_bin_tag(tag, rr)) {
          json fr2;
          auto pp2 = front_pose(fr2);
          rr["front"] = fr2;
          const Pose q = pose();
          if (pp2) {
            const double moved = std::hypot(pp2->first - q.x, pp2->second - q.y);
            event("BIN_REREAD", "tag " + std::to_string(tag) + " re-read up close: shifted " +
              std::to_string(rr.value("shift_m", 0.0)).substr(0, 5) + " m; pre-pose " + std::to_string(moved).substr(0, 5) + " m from here");
            if (moved > 0.03) {
              json nav3;
              r = navigate(pp2->first, pp2->second, 0.0, estops, nav3);
              rr["nav"] = nav3;
            }
          }
        } else {
          event("BIN_REREAD", "tag " + std::to_string(tag) + " not seen up close; keeping the far estimate");
        }
        fr["reread"] = rr;
      }
      info["front"] = fr;
    } else {
      event("BIN_FRONT", "tag " + std::to_string(tag) + ": facing unknown, approaching along the current line");
      r = navigate(bx, by, 0.45, estops, nav);
    }
    info["nav"] = nav;
    if (r != "ok") {
      if (enable_rag_throw_ && r != "cancelled" && !cancel_) {
        event("THROW_FALLBACK", "front approach blocked (" + r + ") at tag " + std::to_string(tag) + "; switching to RAG torque overhead throw");
        const std::string tr = throw_in_bin_rag(tag, cx, cy, nyaw, have_n, held, t0, estops, info);
        if (tr == "ok") {return "ok";}
      }
      if (held && r != "cancelled") {rag_add(grasp_record(*held, 0, "PLACE_FAILED", t0, now_ns(), estops, json{{"miss_reason", r}}));}
      return r;
    }
    if (have_n && !dry_run_) {
      const double face = wrap(nyaw + M_PI);
      for (int k = 0; k < 3 && !cancel_; ++k) {
        rotate_to(face, 0.03);
        const Pose q = pose();
        // 수거함 축(c에서 n 방향 직선) 기준 옆 거리와 축 위 거리
        const double rx = q.x - cx, ry = q.y - cy;
        const double along = rx * std::cos(nyaw) + ry * std::sin(nyaw);
        const double lat = -rx * std::sin(nyaw) + ry * std::cos(nyaw);
        info["front"]["lateral_m_" + std::to_string(k)] = lat;
        if (std::abs(lat) <= bin_lat_tol_m_ || k == 2) {
          if (k == 2 && std::abs(lat) > 0.12 && enable_rag_throw_ && !cancel_) {
            event("THROW_FALLBACK", "lateral offset " + std::to_string(lat).substr(0, 5) + " m blocked by wall/inflation; switching to RAG torque overhead throw");
            const std::string tr = throw_in_bin_rag(tag, cx, cy, nyaw, have_n, held, t0, estops, info);
            if (tr == "ok") {return "ok";}
          }
          break;
        }
        // 축 위 같은 거리 점으로: 그쪽으로 돌아 곧게 가서 다시 마주 본다
        const double ax = cx + along * std::cos(nyaw), ay = cy + along * std::sin(nyaw);
        event("BIN_ALIGN", "lateral " + std::to_string(lat).substr(0, 5) + " m off the bin axis; shifting onto it");
        rotate_to(std::atan2(ay - q.y, ax - q.x), 0.03);
        drive_straight(std::hypot(ax - q.x, ay - q.y), 0.04);
      }
    } else {
      const Pose q = pose();
      rotate_to(std::atan2(by - q.y, bx - q.x));
    }
    for (int k = 0; k < 60 && !cancel_ && !dry_run_ && front_gap() > bin_gap_m_; ++k) {twist(0.04, 0); msleep(50ms);}
    stop_base();
    // 놓는 점: 앞 턱에서 충분히 안쪽(트윈: 0.24 m면 턱에서 6.5 cm 안이라 누운 캔이 턱에 걸려 앞으로 떨어졌다)
    place_x_ = get_parameter("place_x_m").as_double();
    if (dropped("at the bin before release")) {travel(); return "dropped";}
    auto qp = ik_any(place_x_, 0.0, place_z_, {0.6, 0.3, 0.9, 0.0, 1.1});
    if (!qp) {
      info["ik"] = "no IK solution";
      if (held) {rag_add(grasp_record(*held, 0, "PLACE_FAILED", t0, now_ns(), estops, json{{"miss_reason", "no_ik"}}));}
      return "place_failed";
    }
    if (!arm_to(*qp, 1.5)) {
      if (held) {rag_add(grasp_record(*held, 0, "PLACE_FAILED", t0, now_ns(), estops, json{{"miss_reason", "arm_blocked"}}));}
      return "place_failed";
    }
    gripper(grip_open_);
    msleep(500ms);
    carry();
    drive_straight(-0.20);
    travel();
    const std::string k = holding_;
    holding_.clear();
    // 넣은 뒤 확인: 손목 카메라(lk)로 수거함 앞 바닥을 본다. 수거함 입구 앞 0.30 m 안에 물체가 있으면 바깥에 떨어진 것
    if (!dry_run_) {
      msleep(600ms);
      json vd;
      const auto seen = detect_trash(vd, false);
      const double fx = cx + (have_n ? 0.13 * std::cos(nyaw) : 0.0), fy = cy + (have_n ? 0.13 * std::sin(nyaw) : 0.0);
      for (const auto & o : seen) {
        if (std::hypot(o.x - fx, o.y - fy) < 0.30) {
          event("PLACE_MISSED", k + " is on the floor in front of tag " + std::to_string(tag) + " (" + std::to_string(o.x).substr(0, 5) +
            ", " + std::to_string(o.y).substr(0, 5) + ") - not in the bin");
          info["missed_at"] = {o.x, o.y};
          if (held) {
            Item back = *held;
            back.x = o.x; back.y = o.y; back.state = "floor"; back.result.clear();
            for (auto & e : items_) {if (e.id == held->id) {e = back;}}
            rag_add(grasp_record(*held, 0, "PLACE_FAILED", t0, now_ns(), estops, json{{"miss_reason", "fell_outside"}}));
          }
          return "place_failed";
        }
      }
    }
    event("PLACED_IN_BIN", "Placed " + k + " into AprilTag " + std::to_string(tag) + (dry_run_ ? " (dry_run)" : ""));
    if (held) {
      rag_add(grasp_record(*held, 0, "PLACED_IN_BIN", t0, now_ns(), estops,
        json{{"place_joints", std::vector<double>(qp->begin(), qp->end())}, {"bin_odom_xy", {bx, by}}}));
    }
    return "ok";
  }

  // 인플레이션·벽면으로 정면 접근이 막힌 수거함(예: 우측 BinCan)을 위한 토크 계측 + RAG 보간 오버헤드 스로우인
  std::string throw_in_bin_rag(
    int tag, double cx, double cy, double nyaw, bool have_n,
    const Item * held, int64_t t0, int & estops, json & info)
  {
    namespace sf = factrio_brain_mission::safety;
    json th;
    const Pose p_cur = pose();
    const double base_nyaw = have_n ? nyaw : std::atan2(p_cur.y - cy, p_cur.x - cx);

    // 1) 인플레이션 바깥(>=0.28 m 여유) 사선 투척 안전 후보점 탐색 및 주행
    bool reached = false;
    double tx_goal = p_cur.x, ty_goal = p_cur.y;
    const std::vector<double> cand_dists = {0.50, 0.48, 0.45, 0.53};
    const std::vector<double> cand_sides_deg = {-35.0, 35.0, -25.0, 25.0, 0.0};
    if (std::hypot(cx - p_cur.x, cy - p_cur.y) >= 0.40 && std::hypot(cx - p_cur.x, cy - p_cur.y) <= 0.56) {
      reached = true;
    }
    for (double d : cand_dists) {
      if (reached || cancel_) {break;}
      for (double sdeg : cand_sides_deg) {
        const double ang = base_nyaw + sdeg * M_PI / 180.0;
        const double wx = cx + d * std::cos(ang), wy = cy + d * std::sin(ang);
        json cf;
        auto cp = clear_point(wx, wy, 0.27, 0.08, cf);
        if (!cp) {continue;}
        if (std::hypot(cp->first - cx, cp->second - cy) < 0.40 || std::hypot(cp->first - cx, cp->second - cy) > 0.56) {continue;}
        json nav_t;
        if (navigate(cp->first, cp->second, 0.0, estops, nav_t) == "ok") {
          tx_goal = cp->first;
          ty_goal = cp->second;
          th["throw_nav"] = nav_t;
          reached = true;
          break;
        }
      }
    }
    if (!reached) {
      th["error"] = "no_throw_spot";
      info["rag_throw"] = th;
      return "no_throw_spot";
    }

    // 2) 차체 정면 방향 정렬(수거함 벽 법선 반대 방향, 상대 방위각 ±40° 이내) 후 바퀴 완전 정지 고정
    const double face = have_n ? wrap(nyaw + M_PI) : std::atan2(cy - pose().y, cx - pose().x);
    if (!dry_run_) {rotate_to(face, 0.03);}
    stop_base();

    const Pose q_stop = pose();
    const double dist_m = std::clamp(std::hypot(cx - q_stop.x, cy - q_stop.y), 0.40, 0.56);
    const double rel_ang_rad = wrap(std::atan2(cy - q_stop.y, cx - q_stop.x) - q_stop.yaw);
    const double rel_ang_deg = rel_ang_rad * 180.0 / M_PI;

    // 3) Q_HOLD 자세에서 파지 토크(그리퍼 압축 변위/전류) 및 팔 joint2 부하 토크 계측
    const factrio_brain_mission::Joints q_hold{0.0, -0.35, 0.25, 0.30};
    arm_to(q_hold, 1.0);
    if (!dry_run_) {msleep(250ms);}
    {
      json g_chk;
      if (!dry_run_ && !still_holding(g_chk)) {
        event("PLACE_DROPPED", "object lost before RAG overhead throw");
        holding_.clear();
        if (held) {for (auto & it : items_) {if (it.id == held->id) {it.state = "floor"; it.result.clear();}}}
        travel();
        return "dropped";
      }
    }

    double grip_pos = 0.010, q2_act = -0.35, eff_j2 = 0.0;
    {
      std::lock_guard<std::mutex> l(mu_);
      grip_pos = grip_q_;
      q2_act = q_[1];
      eff_j2 = eff_[1];
    }
    const double grip_tau_nm = std::max(0.0, grip_pos - (-0.0084)) * 1200.0 * 0.014;
    const double dtau_j2_nm = std::abs(eff_j2) > 1e-4
      ? std::max(0.0, std::abs(eff_j2) - 0.0763)
      : std::max(0.0, 45.0 * std::abs((-0.35 - q2_act) - (-0.0017)));
    const double est_mass_g = std::clamp(dtau_j2_nm / 0.000320, 18.0, 170.0);

    // 4) 두뇌 서버 /v1/rag/throw 조회 (오프라인 시 내장 보간 폴백)
    double q1_aim = rel_ang_rad * 0.92;
    double q2_wind = -1.18, q2_end = 0.50;
    double q3_wind = -0.15, q3_end = -0.45;
    double q4_wind = -0.20, q4_end = 0.20;
    double t_swing = std::clamp(0.18 + 0.04 * (est_mass_g / 150.0) + 0.05 * ((dist_m - 0.40) / 0.14), 0.17, 0.32);
    double rel_frac = 0.50;
    double q2_trig = -0.60, qd2_trig = 1.5;

    json rag_req{
      {"kind", holding_},
      {"grip_m", grip_pos},
      {"grip_torque_nm", grip_tau_nm},
      {"delta_tau_j2_nm", dtau_j2_nm},
      {"dist_m", dist_m},
      {"angle_deg", rel_ang_deg},
      {"interpolate", true},
    };
    json rag_resp;
    if (http("/v1/rag/throw", rag_req, rag_resp, 3, true) && rag_resp.contains("recommended_params")) {
      const auto & rp = rag_resp["recommended_params"];
      q1_aim = rp.value("q1_aim", q1_aim);
      q2_wind = rp.value("q2_wind", q2_wind);
      q2_end = rp.value("q2_end", q2_end);
      q3_wind = rp.value("q3_wind", q3_wind);
      q3_end = rp.value("q3_end", q3_end);
      q4_wind = rp.value("q4_wind", q4_wind);
      q4_end = rp.value("q4_end", q4_end);
      t_swing = rp.value("t_swing", t_swing);
      rel_frac = rp.value("rel_frac", rel_frac);
      q2_trig = rag_resp.value("vla_joint2_position_trigger_rad", q2_wind + (q2_end - q2_wind) * 0.35);
      qd2_trig = rag_resp.value("vla_joint2_min_vel_trigger_rad_s", 1.5);
      th["rag_matched_id"] = rag_resp.value("matched_id", "");
    } else {
      const double s = rel_frac;
      const double u_r = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
      q2_trig = q2_wind + (q2_end - q2_wind) * u_r;
      th["rag_matched_id"] = "builtin_torque_interp";
    }

    th["pose"] = {{"x", q_stop.x}, {"y", q_stop.y}, {"yaw", q_stop.yaw}, {"dist_m", dist_m}, {"angle_deg", rel_ang_deg}};
    th["torques"] = {{"grip_tau_nm", grip_tau_nm}, {"delta_tau_j2_nm", dtau_j2_nm}, {"est_mass_g", est_mass_g}};
    th["params"] = {{"q1_aim", q1_aim}, {"q2_wind", q2_wind}, {"q2_end", q2_end}, {"t_swing", t_swing}, {"rel_frac", rel_frac}, {"q2_trig", q2_trig}};
    info["rag_throw"] = th;

    event("THROW_RAG", "tag " + std::to_string(tag) + " dist=" + std::to_string(dist_m).substr(0, 4) +
      "m ang=" + std::to_string(std::lround(rel_ang_deg)) + "deg grip_tau=" + std::to_string(grip_tau_nm).substr(0, 5) +
      "Nm mass~" + std::to_string(std::lround(est_mass_g)) + "g t_sw=" + std::to_string(t_swing).substr(0, 5) + "s");

    if (!dry_run_) {
      // 5) 오버헤드 와인드업 (0.70 s 부드럽게 이동)
      {
        trajectory_msgs::msg::JointTrajectory tw;
        tw.joint_names = {"joint1", "joint2", "joint3", "joint4"};
        trajectory_msgs::msg::JointTrajectoryPoint pw;
        pw.positions = {q1_aim, q2_wind, q3_wind, q4_wind};
        pw.velocities = {0.0, 0.0, 0.0, 0.0};
        pw.time_from_start = rclcpp::Duration::from_seconds(0.70);
        tw.points.push_back(pw);
        arm_pub_->publish(tw);
        msleep(750ms);
      }
      stop_base();

      // 6) 고속 5차 다항식 스로우인 스윙 + 실시간 시간/관절각(q2_trig) 스냅 오픈!
      {
        trajectory_msgs::msg::JointTrajectory ts;
        ts.joint_names = {"joint1", "joint2", "joint3", "joint4"};
        const std::array<double, 4> qw = {q1_aim, q2_wind, q3_wind, q4_wind};
        const std::array<double, 4> qe = {q1_aim, q2_end, q3_end, q4_end};
        constexpr int kPts = 12;
        for (int i = 1; i <= kPts; ++i) {
          const double s = static_cast<double>(i) / kPts;
          const double u = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
          const double du = 30.0 * s * s * (1.0 - 2.0 * s + s * s) / std::max(0.10, t_swing);
          trajectory_msgs::msg::JointTrajectoryPoint pt;
          pt.positions.resize(4);
          pt.velocities.resize(4);
          for (int j = 0; j < 4; ++j) {
            pt.positions[j] = qw[j] + (qe[j] - qw[j]) * u;
            pt.velocities[j] = (i == kPts) ? 0.0 : (qe[j] - qw[j]) * du;
          }
          pt.time_from_start = rclcpp::Duration::from_seconds(s * t_swing);
          ts.points.push_back(pt);
        }
        const auto sw0 = mnow();
        arm_pub_->publish(ts);
        bool opened = false;
        const double t_rel = rel_frac * t_swing;
        while (!cancel_) {
          const double el = std::chrono::duration<double>(mnow() - sw0).count();
          double q2_now = -1.0, qd2_now = 0.0;
          {
            std::lock_guard<std::mutex> l(mu_);
            q2_now = q_[1];
            qd2_now = qd_[1];
          }
          if (!opened && (el >= t_rel || (q2_now >= q2_trig && qd2_now >= qd2_trig))) {
            trajectory_msgs::msg::JointTrajectory tg;
            tg.joint_names = {"gripper_left_joint"};
            trajectory_msgs::msg::JointTrajectoryPoint pg;
            pg.positions = {grip_open_};
            pg.time_from_start = rclcpp::Duration::from_seconds(0.04);
            tg.points.push_back(pg);
            grip_pub_->publish(tg);
            opened = true;
          }
          if (el >= t_swing + 0.15) {break;}
          msleep(4ms);
        }
        if (!opened) {gripper(grip_open_, 0.05);}
      }
      msleep(650ms);
      arm_ref_ = {q1_aim, q2_end, q3_end, q4_end};
      travel();
    }

    const std::string k = holding_;
    holding_.clear();
    event("PLACED_IN_BIN", "Thrown " + k + " into AprilTag " + std::to_string(tag) + " via RAG torque overhead throw");
    if (held) {
      rag_add(grasp_record(*held, 0, "PLACED_IN_BIN", t0, now_ns(), estops,
        json{{"action_type", "OVERHEAD_THROW_IN_BIN"}, {"rag_throw", th}, {"bin_odom_xy", {cx, cy}}}));
    }
    return "ok";
  }

  void merge(const Item & it)
  {
    for (auto & e : items_) {
      if (e.kind == it.kind && std::hypot(e.x - it.x, e.y - it.y) < 0.30) {
        if (e.state != "floor" || !e.result.empty()) {return;}     // 이미 처리한 물체는 그대로 둔다
        const int id = e.id;
        const bool inj = e.injected;
        e = it;
        e.id = id;
        e.injected = e.injected || inj;
        return;
      }
    }
    items_.push_back(it);
    items_.back().id = ++item_seq_;
  }

  // ---------------------------------------------------------------- 기술
  json skill(const json & a)
  {
    const std::string act = a.value("do", std::string("answer"));
    current_skill_ = act;
    std::vector<std::string> kinds;
    for (auto & k : a.value("kinds", json::array())) {kinds.push_back(k.get<std::string>());}
    json data = {{"dry_run", dry_run_}};
    int estops = 0;
    auto done = [&](bool ok, const std::string & reason) {
        data["estops"] = estops;
        return json{{"ok", ok}, {"reason", reason.empty() ? json() : json(reason)}, {"data", data}};
      };
    if (act == "survey" || act == "look_around") {
      json dbg;
      if (survey_mode_ == "panorama") {json sr; search_area(kinds, sr); dbg = sr;} else {dbg = survey_here();}
      json found = json::array();
      std::vector<std::string> have;
      for (auto & it : items_) {
        if (it.state == "floor") {found.push_back({{"kind", it.kind}, {"x", it.x}, {"y", it.y}}); have.push_back(it.kind);}
      }
      json missing = json::array();
      for (auto k : {"can", "bottle", "carton"}) {
        const bool want = kinds.empty() || std::find(kinds.begin(), kinds.end(), k) != kinds.end();
        if (want && std::find(have.begin(), have.end(), k) == have.end()) {missing.push_back(k);}
      }
      data["found"] = found;
      data["missing"] = missing;
      data["debug"] = dbg;
      explored_ = true;
      return done(!found.empty(), found.empty() ? "not_found" : "");
    }
    if (act == "scan_bins" && survey_mode_ == "panorama") {
      std::set<int> before;
      for (auto & [t, xy] : bins_) {before.insert(t);}
      json pano = panorama_scan();
      json newly = json::array(), read = json::object();
      for (auto & [t, xy] : bins_) {
        if (!before.count(t)) {newly.push_back(t);}
        read[std::to_string(t)] = {xy.first, xy.second};
      }
      data["read"] = read;
      data["newly"] = newly;
      data["panorama"] = {{"views", pano.value("views", json::array()).size()}, {"image", pano.value("image", std::string())}};
      return done(!bins_.empty(), bins_.empty() ? "not_found" : "");
    }
    if (act == "scan_bins") {
      const Pose p0 = pose();
      const int views = dry_run_ ? 1 : 8;
      json newly = json::array();
      for (int v = 0; v < views && !cancel_ && bins_.size() < 3; ++v) {
        if (v) {rotate_to(p0.yaw + v * M_PI / 4); msleep(600ms);}
        json d;
        for (auto & [t, xy] : detect_tags(d)) {
          if (!bins_.count(t)) {newly.push_back(t);}
          bins_[t] = xy;
        }
      }
      if (!dry_run_) {rotate_to(p0.yaw);}
      json read = json::object();
      for (auto & [t, xy] : bins_) {read[std::to_string(t)] = {xy.first, xy.second};}
      data["read"] = read;
      data["newly"] = newly;
      return done(!bins_.empty(), bins_.empty() ? "not_found" : "");
    }
    if (act == "find") {
      const std::string k = kinds.empty() ? "can" : kinds[0];
      data["kind"] = k;
      const Pose p = pose();
      const Item * best = nullptr;
      for (auto & it : items_) {
        if (it.kind == k && it.state == "floor" && (!best || std::hypot(it.x - p.x, it.y - p.y) < std::hypot(best->x - p.x, best->y - p.y))) {best = &it;}
      }
      if (!best) {return done(false, "not_found");}
      json info;
      const auto r = navigate(best->x, best->y, 0.35, estops, info);
      const Pose q = pose();
      data["x"] = best->x;
      data["y"] = best->y;
      data["dist"] = std::hypot(best->x - q.x, best->y - q.y);
      data["nav"] = info;
      if (r == "ok") {rotate_to(std::atan2(best->y - q.y, best->x - q.x));}
      return done(r == "ok", r == "ok" ? "" : r);
    }
    if (act == "goto") {
      const std::string place = a.value("place", std::string("start"));
      double tx = 0, ty = 0, so = 0;
      if (place == "center") {tx = 0.638; ty = 0.438;}           // 경기장 가운데(출발점 기준, 두뇌 학습 경기장과 같음)
      else if (place.rfind("bin_", 0) == 0) {
        const int tag = place == "bin_can" ? 30 : place == "bin_bottle" ? 31 : 32;
        if (!bins_.count(tag)) {data["unknown_bin"] = tag; return done(false, "not_found");}
        tx = bins_[tag].first; ty = bins_[tag].second; so = 0.40;
      }
      json info;
      const auto r = navigate(tx, ty, so, estops, info);
      data["nav"] = info;
      return done(r == "ok", r == "ok" ? "" : r);
    }
    if (act == "wait") {
      for (int k = 0; k < 150 && !cancel_; ++k) {msleep(100ms);}
      return done(true, "");
    }
    if (act == "pick" || act == "place" || act == "sort") {
      static const std::map<std::string, int> tag_of{{"can", 30}, {"bottle", 31}, {"carton", 32}};
      auto ensure_found = [&]() {
          bool any = false;
          for (auto & it : items_) {
            if (it.state == "floor" && it.result.empty() && !(it.kind == "bottle" && it.lying) &&
              (kinds.empty() || std::find(kinds.begin(), kinds.end(), it.kind) != kinds.end())) {any = true;}
          }
          if (!any) {json s = skill(json{{"do", "survey"}, {"kinds", kinds}});}
        };
      auto next_item = [&]() -> Item * {                        // 로봇→물체 + 물체→수거함 거리가 짧은 것부터(시뮬의 코스트순)
          Item * best = nullptr;
          double bc = 1e9;
          const Pose p = pose();
          for (auto & it : items_) {
            if (it.state != "floor" || !it.result.empty()) {continue;}
            if (!kinds.empty() && std::find(kinds.begin(), kinds.end(), it.kind) == kinds.end()) {continue;}
            double c = std::hypot(it.x - p.x, it.y - p.y);
            const int tg = tag_of.at(it.kind);
            if (bins_.count(tg)) {c += std::hypot(bins_[tg].first - it.x, bins_[tg].second - it.y);}
            if (c < bc) {bc = c; best = &it;}
          }
          return best;
        };
      if (act == "sort" && a.value("continuous", false)) {
        const bool ok = continuous_sort(kinds, estops, data);
        return done(ok, ok ? "" : (cancel_ ? "cancelled" : "error"));
      }
      json results = json::array();
      if (act == "place") {
        if (holding_.empty()) {data["nothing_held"] = true; return done(false, "nothing_held");}
        const std::string bin = a.value("bin", std::string("auto"));
        const int tg = (bin == "auto" || !tag_of.count(bin)) ? tag_of.at(holding_) : tag_of.at(bin);
        const std::string k = holding_;
        json info;
        const auto r = place_held(tg, info, estops);
        for (auto & it : items_) {if (it.state == "held") {it.state = r == "ok" ? "bin" : "held"; it.tag = tg; it.result = r == "ok" ? "correct" : "place_failed";}}
        data["kind"] = k; data["tag"] = tg; data["result"] = r == "ok" ? "correct" : "place_failed"; data["info"] = info;
        return done(r == "ok", r == "ok" ? "" : (r == "no_bin" ? "not_found" : "place_failed"));
      }
      ensure_found();
      // 한 번만 집기(pick) 또는 전부(sort)
      int researched = 0;
      for (int guard = 0; guard < 6 && !cancel_; ++guard) {
        Item * it = next_item();
        if (!it && act == "sort" && survey_mode_ == "panorama" && researched++ < 1) {
          event("SORT_RESEARCH", "nothing sortable left among known items; searching again");
          json sr;
          search_area(kinds, sr);
          it = next_item();
        }
        if (!it) {break;}
        if (it->kind == "bottle" && it->lying) {                 // 누운 페트병은 수거함 깊이(19 cm)보다 길어 넣지 못함(시뮬과 같음)
          it->result = "too_long";
          results.push_back({{"kind", it->kind}, {"result", "too_long"}});
          if (act == "pick") {break;}
          continue;
        }
        const int tg = tag_of.at(it->kind);
        if (act == "sort" && !bins_.count(tg)) {json s = skill(json{{"do", "scan_bins"}});}
        int att = 0;
        json info;
        const auto pr = pick_item(*it, info, att, estops);
        if (pr == "cancelled") {break;}
        if (pr != "ok") {
          it->result = pr == "no_path" ? "no_path" : pr == "blocked" ? "blocked" : pr == "too_long" ? "too_long" : "pick_failed";
          results.push_back({{"kind", it->kind}, {"result", it->result}, {"attempts", att}, {"info", info}});
          if (act == "pick") {break;}
          continue;
        }
        if (act == "pick") {
          results.push_back({{"kind", it->kind}, {"result", "held"}, {"attempts", att}, {"info", info}});
          break;
        }
        json pinfo;
        const auto r = place_held(tg, pinfo, estops);
        it->state = r == "ok" ? "bin" : (r == "dropped" ? "floor" : "held");   // 떨어뜨렸으면 다시 찾을 바닥 물체
        it->tag = tg;
        it->result = r == "ok" ? "correct" : (r == "dropped" ? "" : "place_failed");
        results.push_back({{"kind", it->kind}, {"result", it->result}, {"tag", tg}, {"attempts", att}, {"info", info}, {"place", pinfo}});
        if (r != "ok") {break;}                                  // 들고 있는 채로 두뇌에 알림
      }
      json in_bins = json::array();
      for (auto & it : items_) {if (it.state == "bin") {in_bins.push_back(it.kind);}}
      data["results"] = results;
      data["in_bins"] = in_bins;
      data["holding"] = holding_;
      if (act == "pick") {
        const bool ok = !results.empty() && results.back().value("result", std::string()) == "held";
        data["kind"] = results.empty() ? (kinds.empty() ? "can" : kinds[0]) : results.back().value("kind", std::string("can"));
        data["attempts"] = results.empty() ? 0 : results.back().value("attempts", 1);
        return done(ok, ok ? "" : (results.empty() ? "not_found" : results.back().value("result", std::string("pick_failed"))));
      }
      bool all_ok = !results.empty();
      int placed_n = 0;
      for (auto & r : results) {
        const auto rr = r.value("result", std::string());
        if (rr == "correct") {++placed_n;} else if (rr != "too_long") {all_ok = false;}
      }
      if (placed_n == 0) {all_ok = false;}
      return done(all_ok, results.empty() ? "not_found" : (all_ok ? "" : "error"));
    }
    return done(false, "error");
  }

  // ---------------------------------------------------------------- 연속 분리수거
  // 제자리에서 8방향(dry_run은 1방향) 보며 바닥 쓰레기를 찾아 items_에 합친다.
  json survey_here()
  {
    if (survey_mode_ == "panorama") {                 // 바퀴는 세워 두고 모터 11(joint1) +180° → −180° 파노라마
      drain_injected();
      json pano = panorama_scan();
      drain_injected();
      return json::array({pano});
    }
    drain_injected();
    const Pose p0 = pose();
    const int views = dry_run_ ? 1 : 8;
    json dbg = json::array();
    const int empty_need = std::max(1, floor_empty_frames_);
    for (int v = 0; v < views && !cancel_; ++v) {
      if (v) {rotate_to(p0.yaw + v * M_PI / 4); msleep(600ms);}
      json d;
      const auto found = detect_trash(d);
      for (auto & it : found) {merge(it);}
      std::string kinds;
      for (auto & it : found) {kinds += (kinds.empty() ? "" : ",") + it.kind;}
      const json & rgb = d.contains("rgb") ? d["rgb"] : json::object();
      event("DETECT", d.value("mode", std::string("?")) + " view " + std::to_string(v + 1) + "/" + std::to_string(views) +
        ": " + std::to_string(found.size()) + " trash [" + kinds + "]" +
        (d.contains("depth_unavailable") ? " (depth: " + d["depth_unavailable"].get<std::string>() + ")" : "") +
        (rgb.contains("blobs") ? " rgb blobs " + std::to_string(rgb["blobs"].size()) : "") +
        (rgb.contains("empty_streak") ? " empty_streak " + std::to_string(rgb["empty_streak"].get<int>()) : "") +
        (rgb.contains("error") ? " rgb error: " + rgb["error"].get<std::string>() : "") +
        (d.contains("clusters") ? " depth clusters " + std::to_string(d["clusters"].size()) : ""));
      dbg.push_back(d);
      // RGB 바닥 덩어리가 연속 empty_need프레임 비면 이 자리에서 더 돌지 않고 빠져 다음 탐색으로
      if (floor_empty_streak_ >= empty_need) {
        event("EMPTY_FRAME_SEARCH", "floor blobs empty x" + std::to_string(floor_empty_streak_) +
          "; leave this pose without waiting (need " + std::to_string(empty_need) + ")");
        break;
      }
    }
    if (!dry_run_) {rotate_to(p0.yaw);}
    drain_injected();
    return dbg;
  }

  // 아직 처리하지 않은 바닥 물체 중 (로봇→물체 + 물체→수거함) 거리가 가장 짧은 것
  Item * next_target(const std::vector<std::string> & kinds)
  {
    Item * best = nullptr;
    double bc = 1e9;
    const Pose p = pose();
    for (auto & it : items_) {
      if (it.state != "floor" || !it.result.empty()) {continue;}
      if (!kinds.empty() && std::find(kinds.begin(), kinds.end(), it.kind) == kinds.end()) {continue;}
      double c = std::hypot(it.x - p.x, it.y - p.y);
      const int tg = tag_for(it.kind);
      if (bins_.count(tg)) {c += std::hypot(bins_[tg].first - it.x, bins_[tg].second - it.y);}
      if (c < bc) {bc = c; best = &it;}
    }
    return best;
  }

  // 순찰 경유점: 출발점(오도메트리 원점) 둘레 patrol_radii_m 고리 × patrol_directions 방향 중 코스트맵이 빈 칸
  std::vector<std::pair<double, double>> patrol_points()
  {
    const auto occ = occupancy(pose());
    std::vector<std::pair<double, double>> out;
    for (double r : patrol_radii_) {
      for (int k = 0; k < patrol_n_; ++k) {
        const double a = 2 * M_PI * k / std::max(1, patrol_n_);
        const double x = r * std::cos(a), y = r * std::sin(a);
        int i, j;
        if (cell(x, y, i, j) && !occ[j * kN + i]) {out.emplace_back(x, y);}
      }
    }
    return out;
  }

  void set_state(const std::string & st, const std::string & detail, int cycle)
  {
    json items = json::array();
    for (auto & it : items_) {
      items.push_back({{"id", it.id}, {"kind", it.kind}, {"state", it.state}, {"result", it.result}, {"lying", it.lying}});
    }
    json bins = json::object();
    for (auto & [t, xy] : bins_) {bins[std::to_string(t)] = {xy.first, xy.second};}
    std_msgs::msg::String m;
    m.data = json{{"state", st}, {"detail", detail}, {"cycle", cycle}, {"items", items}, {"bins", bins},
      {"holding", holding_}, {"bag", bag_.running() ? bag_.dir() : std::string()}, {"rag_records", rag_.count()},
      {"dry_run", dry_run_}}.dump();
    state_pub_->publish(m);
    event("STATE", st + (detail.empty() ? "" : " " + detail));
  }

  // 연속 분리수거: 멈춰(취소) 또는 continuous_max_cycles까지 찾기 → 순찰 → 수거함 → 집기 → 넣기를 되풀이한다.
  bool continuous_sort(const std::vector<std::string> & kinds, int & estops, json & data)
  {
    json results = json::array();
    int cycle = 0, placed = 0, idle = 0, hold_retry = 0;
    size_t vp = 0;
    event("CONTINUOUS_START", "kinds=" + json(kinds).dump() + " bag=" + (bag_.running() ? bag_.dir() : std::string("off")) +
      " arm_mode=" + arm_mode_ + (dry_run_ ? " dry_run" : ""));
    while (!cancel_) {
      ++cycle;
      if (continuous_max_cycles_ > 0 && cycle > continuous_max_cycles_) {event("CONTINUOUS_LIMIT", "cycles " + std::to_string(cycle - 1)); break;}
      if (bag_.running() && bag_.elapsed_s() > bag_max_s_) {stop_bag("bag_max_s reached");}
      drain_injected();
      // 들고 있는데 못 넣었으면 먼저 다시 넣어 본다(세 번까지)
      if (!holding_.empty()) {
        if (++hold_retry > 3) {event("ERROR", "holding " + holding_ + " but cannot place; stopping continuous loop"); break;}
        set_state("PLACE_RETRY", holding_, cycle);
        Item * held = nullptr;
        for (auto & it : items_) {if (it.state == "held") {held = &it;}}
        json pinfo;
        const int tg = tag_for(holding_);
        if (!bins_.count(tg)) {skill(json{{"do", "scan_bins"}});}
        const auto r = place_held(tg, pinfo, estops, held);
        if (r == "cancelled") {break;}
        if (r == "ok" && held) {held->state = "bin"; held->tag = tg; held->result = "correct"; ++placed;}
        continue;
      }
      hold_retry = 0;
      // 1) 찾기: 제자리 8방향 → 없으면 순찰 경유점 하나로 가서 다시
      if (!next_target(kinds)) {set_state("SURVEY", "8 directions here", cycle); survey_here();}
      if (!next_target(kinds) && !cancel_) {
        json cov;
        auto vps = coverage_viewpoints(cov);        // 지도가 있으면 지도 기반 순찰 지점, 없으면 출발점 둘레 고리
        if (vps.empty()) {vps = patrol_points();}
        if (!vps.empty()) {
          const auto [vx, vy] = vps[vp % vps.size()];
          ++vp;
          char b[96];
          std::snprintf(b, sizeof(b), "viewpoint %zu/%zu (%.2f, %.2f)", (vp - 1) % vps.size() + 1, vps.size(), vx, vy);
          set_state("PATROL", b, cycle);
          json nav;
          const auto r = navigate(vx, vy, 0.0, estops, nav);
          if (r == "cancelled") {break;}
          if (r == "ok") {set_state("SURVEY", "at viewpoint", cycle); survey_here();}
        }
      }
      Item * it = next_target(kinds);
      // RGB 바닥이 연속 비었으면 idle_wait 없이 바로 다음 경유점 이동(또는 제자리 회전)
      if (!it && floor_empty_streak_ >= std::max(1, floor_empty_frames_)) {
        floor_empty_streak_ = 0;
        json cov;
        auto vps = coverage_viewpoints(cov);
        if (vps.empty()) {vps = patrol_points();}
        if (!vps.empty()) {
          const auto [vx, vy] = vps[vp % vps.size()];
          ++vp;
          char b[128];
          std::snprintf(b, sizeof(b), "empty x%d, go viewpoint %zu/%zu (%.2f, %.2f)",
            std::max(1, floor_empty_frames_), (vp - 1) % vps.size() + 1, vps.size(), vx, vy);
          set_state("PATROL", b, cycle);
          event("EMPTY_FRAME_SEARCH", b);
          json nav;
          const auto r = navigate(vx, vy, 0.0, estops, nav);
          if (r == "cancelled") {break;}
        } else {
          set_state("SURVEY", "empty frames, rotate in place", cycle);
          event("EMPTY_FRAME_SEARCH", "no viewpoint; rotate in place +45 deg");
          rotate_to(wrap(pose().yaw + M_PI / 4));
        }
        continue;
      }
      if (!it) {
        ++idle;
        set_state("IDLE", "no trash found (idle " + std::to_string(idle) + "); waiting " + std::to_string(idle_wait_s_).substr(0, 4) + " s", cycle);
        sleep_for_s(idle_wait_s_);
        continue;
      }
      idle = 0;
      // 2) 수거함 태그
      const int tg = tag_for(it->kind);
      if (!bins_.count(tg)) {set_state("SCAN_BINS", "need AprilTag " + std::to_string(tg), cycle); skill(json{{"do", "scan_bins"}});}
      if (!bins_.count(tg)) {
        it->result = "no_bin";
        event("BIN_TAG_NOT_FOUND", "AprilTag " + std::to_string(tg) + " not visible");
        results.push_back({{"kind", it->kind}, {"result", "no_bin"}, {"tag", tg}});
        continue;
      }
      if (it->kind == "bottle" && it->lying) {                    // 누운 페트병은 수거함 깊이보다 길다(시뮬과 같은 규칙)
        it->result = "too_long";
        results.push_back({{"kind", it->kind}, {"result", "too_long"}});
        continue;
      }
      // 3) 집기
      set_state("PICK", it->kind + " #" + std::to_string(it->id), cycle);
      int att = 0;
      json info;
      const auto pr = pick_item(*it, info, att, estops);
      if (pr == "cancelled") {break;}
      if (pr != "ok") {
        it->result = pr;
        results.push_back({{"kind", it->kind}, {"result", pr}, {"attempts", att}});
        continue;
      }
      // 4) 넣기
      set_state("PLACE", it->kind + " -> AprilTag " + std::to_string(tg), cycle);
      json pinfo;
      const auto r = place_held(tg, pinfo, estops, it);
      if (r == "cancelled") {break;}
      it->state = r == "ok" ? "bin" : (r == "dropped" ? "floor" : "held");    // 떨어뜨렸으면 다시 찾을 바닥 물체
      it->tag = tg;
      it->result = r == "ok" ? "correct" : (r == "dropped" ? "" : "place_failed");
      if (r == "ok") {++placed;}
      results.push_back({{"kind", it->kind}, {"result", it->result}, {"tag", tg}, {"attempts", att}});
    }
    set_state(cancel_ ? "CANCELLED" : "CONTINUOUS_END", "placed " + std::to_string(placed), cycle);
    json in_bins = json::array();
    for (auto & it : items_) {if (it.state == "bin") {in_bins.push_back(it.kind);}}
    data["results"] = results;
    data["in_bins"] = in_bins;
    data["holding"] = holding_;
    data["cycles"] = cycle;
    data["placed"] = placed;
    data["continuous"] = true;
    data["bag"] = bag_.dir();
    data["rag_records"] = rag_.count();
    return placed > 0 || cancel_;
  }

  // ---------------------------------------------------------------- bag 기록
  void start_bag()
  {
    if (bag_.running()) {return;}
    std::error_code ec;
    std::filesystem::create_directories(bag_dir_, ec);
    const double free = factrio_brain_mission::BagRecorder::free_gb(bag_dir_);
    if (free >= 0 && free < bag_min_free_gb_) {
      event("BAG_SKIPPED", "free disk " + std::to_string(free).substr(0, 4) + " GB < " + std::to_string(bag_min_free_gb_).substr(0, 4) + " GB");
      return;
    }
    std::vector<std::string> topics = bag_topics_;
    if (bag_raw_color_) {topics.push_back("/camera/color/image_raw");}
    const std::string out = bag_dir_ + "/" + run_id_;
    recording_ = true;                                         // 손목 JPEG를 먼저 내기 시작
    if (!bag_.start(out, topics, bag_storage_, bag_preset_, bag_dir_ + "/" + run_id_ + ".record.log")) {
      recording_ = false;
      event("BAG_ERROR", bag_.error());
      return;
    }
    event("BAG_START", out + " (" + std::to_string(topics.size()) + " topics, " + bag_storage_ + ")");
  }

  void stop_bag(const std::string & why)
  {
    if (!bag_.running()) {return;}
    const std::string dir = bag_.dir();
    const bool ok = bag_.stop();
    recording_ = false;
    event(ok ? "BAG_STOP" : "BAG_ERROR", dir + (ok ? " closed (metadata.yaml)" : " metadata.yaml missing") + " - " + why);
  }

  json facts()
  {
    const Pose p = pose();
    json its = json::array();
    for (auto & it : items_) {
      its.push_back({{"kind", it.kind}, {"x", it.x}, {"y", it.y}, {"state", it.state}, {"lying", it.lying},
        {"tag", it.tag ? json(it.tag) : json()}, {"result", it.result.empty() ? json() : json(it.result)}});
    }
    json bins = json::object();
    for (auto & [t, xy] : bins_) {bins[std::to_string(t)] = {xy.first, xy.second};}
    return {{"robot", {{"x", p.x}, {"y", p.y}, {"yaw", p.yaw}}}, {"items", its}, {"bins", bins},
      {"holding", holding_.empty() ? json() : json(holding_)},
      {"cam_mode", holding_.empty() ? "wrist+body" : "body"},
      {"explored_all", explored_}};
  }

  // ---------------------------------------------------------------- 팔 집기 시험(바퀴 없음)
  // /brain_mission/pick_test {"profiles":["linear","quintic","quintic_fast"], "place_back":true, "hold_s":1.0}
  // 방식마다: lk 자세(준비, 시간 제외) → 깊이로 앞 물체 측정 → [집기 직전 → 내려가기 → 쥐기 → 들기 → 들고 있기 →
  // 내려놓기 → 놓기 → 물러나기 → lk] 단계별 시간·도착·추종 오차를 /brain_mission/pick_test_result와 rag_dir/pick_tests.jsonl에.
  // 바퀴 명령 없음. st·jog와 같은 팔 동작 잠금을 잡는다. dry_run이면 계획만.
  struct FrontObject
  {
    bool ok{false};
    double cx{0}, cy{0}, top{0}, floor{0}, axis{0}, length{0}, width{0}, r_near{0};
    int n{0};
  };

  // 로봇 앞(base_link x 0.10~0.45 m, |y| < 0.28 m) 바닥 위 깊이 점 → 물체 중심·윗면·긴 축·로봇 중심에서 가장 가까운 거리
  FrontObject front_object(json & dbg, std::optional<std::pair<double, double>> expect = std::nullopt, double gate = 0.10)
  {
    FrontObject o;
    auto f = fresh_rgbd(now_s() + 0.1, 2.0);
    if (!f) {dbg["error"] = "no /rgbd/frame"; return o;}
    cv::Mat depth = decode(f->depth.data, cv::IMREAD_UNCHANGED);
    cv::Mat color = decode(f->color.data, cv::IMREAD_COLOR);
    if (color.empty()) {dbg["error"] = "color decode"; return o;}
    depth = maybe_depth_pro2(f, depth, dbg);
    if (depth.empty() || depth.type() != CV_16UC1) {dbg["error"] = "depth decode"; return o;}
    const std::string frame = f->camera_info.header.frame_id.empty() ? "camera_color_optical_frame" : f->camera_info.header.frame_id;
    auto T = tf_to_base(frame);
    auto F = tf_to_base("base_footprint");
    if (!T) {dbg["error"] = "no tf"; return o;}
    o.floor = F ? F->getOrigin().z() : -0.01;
    const double sx = static_cast<double>(depth.cols) / color.cols;
    const auto & K = f->camera_info.k;
    const double fx = K[0] * sx, fy = K[4] * sx, cx = K[2] * sx, cy = K[5] * sx;
    // 바닥 평면을 깊이에서 직접 맞춘다(RANSAC). st 자세에서는 TF 바닥보다 4 cm쯤 낮게·기울게 찍혀(실물 12-07)
    // 고정 바닥 높이로 거르면 누운 종이팩(3.7 cm)이 통째로 빠진다. 평면이 안 맞으면 TF 바닥을 쓴다.
    // 12-08 사용자: 컬러로 물체(종이팩)를 가르고 Depth Pro 2 깊이로 분별. 카펫은 회색(채도 낮음)이라
    //   채도가 높거나 아주 밝은(흰 종이) 화소만 물체 후보로 둔다. 후보가 너무 적으면 마스크를 쓰지 않는다(예전 방식)
    cv::Mat hsv, objmask;
    cv::cvtColor(color, hsv, cv::COLOR_BGR2HSV);
    {
      std::vector<cv::Mat> ch;
      cv::split(hsv, ch);
      const int smin = get_parameter("obj_sat_min").as_int(), vmin = get_parameter("obj_white_v_min").as_int();
      objmask = (ch[1] >= smin) | (ch[2] >= vmin);
      cv::morphologyEx(objmask, objmask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
    }
    const int mask_px = cv::countNonZero(objmask);
    const bool use_mask = mask_px > 0.004 * objmask.total();
    dbg["color_mask"] = {{"px", mask_px}, {"used", use_mask}};
    std::vector<cv::Point3d> raw;
    std::vector<char> raw_obj;
    for (int v = 0; v < depth.rows; ++v) {
      for (int u = 0; u < depth.cols; ++u) {
        // 화면 하단 중앙에 늘 찍히는 자기 그리퍼 손가락 마스킹(검은 손가락은 채도·밝기가 낮아 컬러 마스크에도 안 들어간다)
        const int cu = std::min(color.cols - 1, static_cast<int>(u / sx)), cv_ = std::min(color.rows - 1, static_cast<int>(v / sx));
        const bool is_obj = use_mask && objmask.at<uchar>(cv_, cu);
        if (!is_obj && v > depth.rows * 62 / 100 && u > depth.cols * 15 / 100 && u < depth.cols * 65 / 100) {continue;}
        const uint16_t mm = depth.at<uint16_t>(v, u);
        if (mm == 0 || mm > 1500) {continue;}
        const double z = mm / 1000.0;
        const tf2::Vector3 pb = (*T) * tf2::Vector3((u - cx) / fx * z, (v - cy) / fy * z, z);
        if (pb.x() < 0.10 || pb.x() > 0.60 || std::abs(pb.y()) > 0.35) {continue;}
        // Depth Pro 2가 채우는 자기 차체는 뺀다. 12-08: 예전엔 없는 앞 D435 마운트(x < 0.18)까지 빼서 정면 0.19 m 종이팩의
        //   가까운 절반이 잘려 중심이 멀어지고 축이 90° 뒤집혔다 → URDF 차체(x ≤ 0.069, |y| ≤ 0.133)·Pi 카메라만
        if (pb.x() < 0.085 && std::abs(pb.y()) < 0.145) {continue;}
        if (pb.z() < o.floor - 0.10 || pb.z() > o.floor + 0.25) {continue;}
        raw.emplace_back(pb.x(), pb.y(), pb.z());
        raw_obj.push_back(is_obj ? 1 : 0);
      }
    }
    double pa = 0, pbx = 0, pby = 0;          // 바닥: z = pa + pbx·x + pby·y (base_link)
    bool plane = false;
    if (raw.size() > 300) {
      std::mt19937 rng(7);
      std::uniform_int_distribution<size_t> pick(0, raw.size() - 1);
      size_t best = 0;
      for (int it = 0; it < 150; ++it) {
        const auto & A = raw[pick(rng)]; const auto & B = raw[pick(rng)]; const auto & C = raw[pick(rng)];
        const cv::Vec3d n = cv::Vec3d(B - A).cross(cv::Vec3d(C - A));
        if (std::abs(n[2]) < 1e-9 || std::hypot(n[0], n[1]) > 0.35 * std::abs(n[2])) {continue;}   // 20° 넘게 기운 면은 바닥 아님
        const double bx = -n[0] / n[2], by = -n[1] / n[2], a = A.z - bx * A.x - by * A.y;
        size_t cnt = 0;
        for (size_t k = 0; k < raw.size(); k += 4) {if (std::abs(raw[k].z - (a + bx * raw[k].x + by * raw[k].y)) < 0.008) {++cnt;}}
        if (cnt > best) {best = cnt; pa = a; pbx = bx; pby = by;}
      }
      plane = best * 4 > raw.size() / 4;
    }
    if (!plane) {pa = o.floor; pbx = pby = 0;}
    dbg["floor_plane"] = {{"fit", plane}, {"z_at_0.3m", pa + pbx * 0.3}, {"tf_floor", o.floor}};
    auto floor_at = [&](double x, double y) {return pa + pbx * x + pby * y;};
    std::vector<cv::Point3d> pts;
    for (size_t k = 0; k < raw.size(); ++k) {
      const auto & q = raw[k];
      if (q.x > 0.45 || std::abs(q.y) > 0.28) {continue;}
      if (use_mask && !raw_obj[k]) {continue;}             // 컬러로 물체인 화소만
      const double h = q.z - floor_at(q.x, q.y);
      if (h < (use_mask ? 0.004 : 0.012) || h > 0.20) {continue;}   // 컬러로 가른 점은 낮은 옆면도 쓴다
      pts.push_back(q);
    }
    dbg["points"] = pts.size();
    if (pts.size() < 40) {dbg["error"] = "no object in front"; return o;}
    auto med = [](std::vector<double> v) {std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2];};
    std::vector<double> xs, ys;
    for (auto & p : pts) {xs.push_back(p.x); ys.push_back(p.y);}
    const double mx0 = expect ? expect->first : med(xs), my0 = expect ? expect->second : med(ys);
    const double rad = expect ? gate : 0.12;                 // 예상 위치가 있으면 그 근처 점만(케이블 등 섞임 방지)
    std::vector<cv::Point3d> in;
    for (auto & p : pts) {if (std::hypot(p.x - mx0, p.y - my0) < rad) {in.push_back(p);}}
    if (expect) {dbg["expect"] = {mx0, my0, rad};}
    if (in.size() < 30) {dbg["error"] = "object points too sparse"; return o;}
    double mx = 0, my = 0;
    std::vector<double> zs;
    for (auto & p : in) {mx += p.x; my += p.y;}
    mx /= in.size();
    my /= in.size();
    const double fl = floor_at(mx, my);       // 물체 자리 바닥(평면) → 높이는 평면 기준, 절대 z는 TF 바닥 + 높이
    for (auto & p : in) {zs.push_back(o.floor + (p.z - floor_at(p.x, p.y)));}
    dbg["floor_at_object"] = fl;
    double sxx = 0, syy = 0, sxy = 0, rn = 1e9;
    for (auto & p : in) {
      sxx += (p.x - mx) * (p.x - mx); syy += (p.y - my) * (p.y - my); sxy += (p.x - mx) * (p.y - my);
      rn = std::min(rn, std::hypot(p.x, p.y));
    }
    sxx /= in.size(); syy /= in.size(); sxy /= in.size();
    std::sort(zs.begin(), zs.end());
    o.top = zs[static_cast<size_t>(0.95 * (zs.size() - 1))];
    o.axis = 0.5 * std::atan2(2 * sxy, sxx - syy);
    const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
    const double l1 = tr / 2 + std::sqrt(std::max(0.0, tr * tr / 4 - det));
    o.length = 4 * std::sqrt(l1);
    o.width = 4 * std::sqrt(std::max(0.0, tr - l1));
    o.cx = mx;
    o.cy = my;
    o.r_near = rn;
    if (o.width < 0.02 && o.length > 0.08) {                  // 가늘고 긴 덩어리(케이블)는 쓰레기가 아님
      dbg["error"] = "thin long object (cable?)";
      dbg["object"] = {{"cx", mx}, {"cy", my}, {"length", o.length}, {"width", o.width}};
      return o;
    }
    const double h_obj = o.top - o.floor;
    if (h_obj > 0.14 || o.width > 0.14 || o.length > 0.24) {  // 의자 바퀴·다리 등 가구 크기 제외
      dbg["error"] = "object too large/tall (furniture/chair?)";
      dbg["object"] = {{"cx", mx}, {"cy", my}, {"top_above_floor", h_obj}, {"length", o.length}, {"width", o.width}};
      return o;
    }
    o.n = static_cast<int>(in.size());
    o.ok = true;
    dbg["object"] = {{"cx", mx}, {"cy", my}, {"top_above_floor", o.top - o.floor}, {"axis_deg", o.axis * 180 / M_PI},
      {"length", o.length}, {"width", o.width}, {"r_near", rn}, {"n", o.n}};
    return o;
  }

  struct GraspPlan
  {
    bool ok{false};
    std::string why;
    factrio_brain_mission::Joints qg{}, qp{};
    double pitch{0}, gz{0}, th{0}, axis_off{0};
    bool lying{false};
  };

  // 집기 계획: 누운 물체는 높이의 65%(손가락과 바닥 약 2 cm), 선 물체는 55%. 그리퍼는 팔 평면에 수직으로 닫히므로
  // 누운 물체의 긴 축이 팔 방향과 30° 안이어야 한다. 손 기울기 후보 중 경로 간격 검사를 통과하는 첫 값.
  // 정면 직진 어프로치(실물 12-08 사용자 요구): 라이다·바디캠 정면 = 물체 중심, 차체 = 긴 축과 나란히, 팔 joint1 ≈ 0.
  //   (1) 정면(cy 0)에서 IK·마운트가 되는 거리 d를 찾는다 (2) 물체 중심에서 긴 축 따라 d 뒤의 점으로: 회전 → 직진 → 긴 축으로 회전
  //   (3) 정면으로 다시 재서 계획. 안 되면 false(옆 어프로치로 넘긴다)
  bool front_straight(FrontObject o, GraspPlan & plan, json & rep)
  {
    // (1) 거리 d
    double d = -1;
    // URDF: 차체 충돌 상자 앞 끝 x 0.069(높이 0~0.104), Pi 카메라 x 0.076·z 0.056 이상 → 누운 물체 가까운 끝이 0.08 m 앞이면 된다
    const double dmin = 0.069 + 0.012 + 0.5 * std::max(o.length, 0.10);
    json sweep = json::array();
    for (int k = 0; k <= 22; ++k) {
      const double x = 0.14 + 0.01 * k;
      if (x < dmin - 1e-9) {continue;}
      FrontObject t = o; t.cx = x; t.cy = 0; t.axis = 0;
      json pj;
      if (plan_grasp(t, pj).ok) {sweep.push_back(x);}
    }
    rep["ok_x"] = sweep;
    // 첫 후보 손 기울기(grasp_pitch_lying)로 풀리는 거리만 남겨 그 가운데로(12-08: 비스듬한 0.90만 실물에서 잡았다)
    {
      std::vector<double> first;
      for (double x : sweep) {
        FrontObject t = o; t.cx = x; t.cy = 0; t.axis = 0;
        json pj;
        const auto g = plan_grasp(t, pj);
        if (g.ok && std::abs(g.pitch - grasp_pitch_lying_) < 1e-6) {first.push_back(x);}
      }
      rep["ok_x_first_pitch"] = first;
      if (!first.empty()) {d = first[first.size() / 2];} else if (!sweep.empty()) {d = sweep[sweep.size() / 2];}
    }   // 되는 거리 가운데(앞뒤 주행 오차에 양쪽 여유)
    rep["d_min_mount"] = dmin;
    rep["d"] = d;
    if (d < 0) {rep["why"] = "no front (cy 0) grasp distance: IK reach vs camera mount"; return false;}
    // (2) 이동
    double a = o.axis;
    while (a > M_PI / 2) {a -= M_PI;}
    while (a < -M_PI / 2) {a += M_PI;}
    // 12-08 실물: 첫 측정 축이 -82°(일부만 보여 90° 뒤집힘)라 차체를 82° 돌려 엉뚱한 데로 갔다.
    // 길이가 폭보다 충분히 길지 않거나 45° 넘게 틀어졌다고 나오면 축을 믿지 않고 물체 쪽(방위)만 본다 → 가까이 가서 다시 잰다
    const bool axis_ok = o.length >= 0.09 && o.length >= 1.35 * o.width && std::abs(a) <= M_PI / 4;
    rep["axis_trusted"] = axis_ok;
    if (!axis_ok) {a = std::atan2(o.cy, o.cx);}
    // 12-08: 이미 정면(옆 2 cm, 축 10° 안)이고 그 거리에서 집기가 되면 움직이지 않는다(뒤 공간 없을 때 멈추던 문제)
    // 12-08: 0.15 m에서 제자리로 집으려다 팔이 바짝 접혀 사전 자세에 못 갔다 → 계산 거리 d와 2 cm 안일 때만
    if (axis_ok && std::abs(o.cy) < 0.02 && std::abs(a) < 10 * M_PI / 180 && std::abs(o.cx - d) < 0.02) {
      FrontObject t = o;
      json pj;
      if (plan_grasp(t, pj).ok) {
        rep["stay"] = true;
        plan = plan_grasp(t, pj);
        rep["plan"] = pj;
        return true;
      }
    }
    const double gx = o.cx - d * std::cos(a), gy = o.cy - d * std::sin(a);   // 지금 로봇 기준 목표 위치
    rep["move"] = {{"goal", {gx, gy}}, {"final_rel_deg", a * 180 / M_PI}};
    if (dry_run_) {return false;}
    const Pose p0 = pose();
    const double dist = std::hypot(gx, gy);
    if (o.r_near < 0.22 && rear_gap() > 0.20) {drive_straight(-0.08, 0.05); rep["back_first"] = 0.08;}
    if (dist > 0.015) {
      const Pose p1 = pose();
      // 목표점(odom)
      const double wx = p0.x + std::cos(p0.yaw) * gx - std::sin(p0.yaw) * gy, wy = p0.y + std::sin(p0.yaw) * gx + std::cos(p0.yaw) * gy;
      double h = std::atan2(wy - p1.y, wx - p1.x);
      double dd = std::hypot(wx - p1.x, wy - p1.y);
      if (std::abs(wrap(h - p1.yaw)) > M_PI / 2) {h = wrap(h + M_PI); dd = -dd;}   // 뒤쪽이면 후진
      if (dd < 0 && rear_gap() < -dd + 0.08) {rep["why"] = "no room behind for the front move"; return false;}
      rotate_to(h, 0.03);
      drive_straight(dd, 0.05);
    }
    rotate_to(wrap(p0.yaw + a), 0.03);
    // (3) 정면 재측정
    arm_to(look_toward(0.0), 1.5);
    msleep(600ms);
    json dbg, pj;
    const FrontObject o2 = front_object(dbg);
    rep["post_detect"] = dbg;
    if (!o2.ok) {rep["why"] = "no object after the front move"; return false;}
    rep["after"] = {{"cx", o2.cx}, {"cy", o2.cy}, {"axis_rel_deg", o2.axis * 180 / M_PI}};
    plan = plan_grasp(o2, pj);
    rep["plan"] = pj;
    if (!plan.ok) {rep["why"] = plan.why; return false;}
    return true;
  }

  GraspPlan plan_grasp(const FrontObject & o, json & out)
  {
    namespace sf = factrio_brain_mission::safety;
    GraspPlan g;
    const double h = o.top - o.floor;
    g.lying = h < 0.075;
    grasp_lying_frac_ = get_parameter("grasp_lying_frac").as_double();       // 실행 중 ros2 param set으로 바꿔 시험
    const double zoff = get_parameter("grasp_z_offset_m").as_double();   // 실물 12-08: 바닥을 긁었다 → 손끝을 올린다
    g.gz = zoff + std::max(0.017, o.floor + (g.lying ? std::clamp(h * grasp_lying_frac_, 0.025, std::max(0.025, h - 0.008)) : std::clamp(h * grasp_stand_frac_, 0.04, 0.09)));
    g.th = std::atan2(o.cy, o.cx + 0.080);
    FrontObject o_in = o;
    if (g.lying) {   // 누운 물체: 측정 중심을 팔 방향으로 grasp_fwd_offset_m 만큼 민다
      const double fo = get_parameter("grasp_fwd_offset_m").as_double();
      o_in.cx += fo * std::cos(g.th);
      o_in.cy += fo * std::sin(g.th);
    }
    const FrontObject & o2 = o_in;
    g.axis_off = std::abs(std::remainder(o.axis - g.th, M_PI));
    out = {{"grasp_xyz", {o2.cx, o2.cy, g.gz}}, {"measured_xy", {o.cx, o.cy}}, {"lying", g.lying}, {"arm_dir_deg", g.th * 180 / M_PI},
      {"axis_vs_arm_deg", g.axis_off * 180 / M_PI}};
    if (g.lying && o.length > 0.08 && g.axis_off > 30 * M_PI / 180) {g.why = "long axis not along arm direction"; return g;}
    const std::vector<double> pitches = g.lying ? std::vector<double>{grasp_pitch_lying_, 1.0, 0.8, 1.15, 1.3, 1.45} :
      std::vector<double>{grasp_pitch_stand_, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2};
    for (double pt : pitches) {
      const double back = grasp_back_m_;
      auto q = ik_.inverse({o2.cx, o2.cy, g.gz}, pt);
      auto pp = ik_.inverse({o2.cx - back * std::cos(pt) * std::cos(g.th), o2.cy - back * std::cos(pt) * std::sin(g.th),
        g.gz + back * std::sin(pt)}, pt);
      if (!q || !pp || ik_.margin(*q) <= 0.05 || ik_.margin(*pp) <= 0.05) {continue;}
      const sf::J jg{(*q)[0], (*q)[1], (*q)[2], (*q)[3]}, jp{(*pp)[0], (*pp)[1], (*pp)[2], (*pp)[3]};
      if (!sf::pose_clear(jp, chk(false)) || !sf::safe_segment(jp, jg, chk(true))) {continue;}
      g.qg = *q;
      g.qp = *pp;
      g.pitch = pt;
      g.ok = true;
      out["pitch"] = pt;
      out["qg"] = std::vector<double>(q->begin(), q->end());
      out["qp"] = std::vector<double>(pp->begin(), pp->end());
      return g;
    }
    g.why = "no safe IK (reach or camera mount)";
    return g;
  }

  // 측정 자세: lk에서 joint1만 물체 쪽(dir)으로
  factrio_brain_mission::Joints look_toward(double dir)
  {
    const auto & k = factrio_brain_mission::safety::kLook;
    // 12-08: 사용자가 그리퍼캠으로 고른 측정 자세(look_pose [j2, j3, j4])가 있으면 그걸 쓴다. 비우면 lk(kLook)
    if (look_pose_.size() == 3) {return {std::clamp(dir, -1.2, 1.2), look_pose_[0], look_pose_[1], look_pose_[2]};}
    return {std::clamp(dir, -1.2, 1.2), k[1], k[2], k[3]};
  }

  // 차체 뒤쪽(base_link x < −0.15, |y| < 0.22) 라이다 최소 거리에서 뒤 모서리(−0.197)를 뺀 값
  double rear_gap()
  {
    sensor_msgs::msg::LaserScan::SharedPtr sc;
    {
      std::lock_guard<std::mutex> l(mu_);
      sc = scan_;
    }
    double best = 9;
    std::vector<double> gaps;
    if (!sc) {return -1;}
    for (size_t k = 0; k < sc->ranges.size(); ++k) {
      const double r = sc->ranges[k];
      if (!std::isfinite(r) || r < 0.12) {continue;}
      const double a = sc->angle_min + k * sc->angle_increment;
      const double x = -0.036 + r * std::cos(a), y = r * std::sin(a);
      if (x < -0.15 && std::abs(y) < 0.22) {gaps.push_back(-x - 0.197);}
    }
    // 12-08 실물: 뒤 왼쪽 134°에 점 하나(차체 부품·잡음)가 늘 0.001 m로 잡혀 뒤로 못 갔다 → 세 번째로 가까운 점
    std::sort(gaps.begin(), gaps.end());
    if (gaps.size() >= 3) {best = gaps[2];}
    return best;
  }

  // 주행 어프로치: 물체가 팔 앞 집기 가능한 자리(옆으로 0.15 m, 앞으로 0.17 m)에 오고 긴 축이 팔 방향과 맞게
  //   후진 b(제자리 회전 때 앞 카메라 마운트가 물체를 쓸지 않게) → 회전 ψ → 전진 s. 끝나면 팔을 물체 쪽으로 돌려 다시 잰다.
  // 반환: 최종 측정 자세 joint1 방향, 측정·계획. 실패하면 why.
  bool approach_for_pick(json & rep, double & look_dir, FrontObject & obj, GraspPlan & plan, const std::string & side_req,
    std::optional<std::pair<double, double>> expect = std::nullopt)
  {
    namespace sf = factrio_brain_mission::safety;
    json steps = json::array();
    double first_h = 0;
    for (int iter = 0; iter < 3 && !cancel_; ++iter) {
      // 첫 측정을 st(접힌 자세)에서: lk는 30 cm 앞 바닥이 시야 아래로 빠진다(실물 12-07, 누운 종이팩)
      const bool st_look = iter == 0 && look_st_;
      if (!arm_to(st_look ? factrio_brain_mission::Joints{sf::kRest[0], sf::kRest[1], sf::kRest[2], sf::kRest[3]} : look_toward(look_dir), 1.5)) {
        rep["why"] = "arm to look pose failed"; return false;
      }
      msleep(800ms);
      json dbg, pj;
      obj = front_object(dbg, expect);
      if (st_look) {dbg["look"] = "st";}
      if (!obj.ok) {rep["why"] = "no object: " + dbg.value("error", std::string()); rep["steps"] = steps; return false;}
      // 다시 잰 물체 높이가 처음과 3 cm 넘게 다르면 다른 물체(실물 12-07: 누운 종이팩 3.6 cm → 옆 의자 다리 18 cm를 집으러 감)
      if (iter == 0) {
        first_h = obj.top - obj.floor;
      } else if (std::abs((obj.top - obj.floor) - first_h) > 0.03) {
        rep["why"] = "re-measured object height " + std::to_string(obj.top - obj.floor).substr(0, 5) + " m differs from first " +
          std::to_string(first_h).substr(0, 5) + " m; different object, stopping";
        steps.push_back({{"iter", iter}, {"detect", dbg["object"]}});
        rep["steps"] = steps;
        return false;
      }
      if (expect && iter > 0 && std::hypot(obj.cx - expect->first, obj.cy - expect->second) > 0.08) {
        rep["why"] = "object not where expected after the move; stopping";
        steps.push_back({{"iter", iter}, {"detect", dbg["object"]}});
        rep["steps"] = steps;
        return false;
      }
      plan = plan_grasp(obj, pj);
      json st = {{"iter", iter}, {"look_dir_deg", look_dir * 180 / M_PI}, {"detect", dbg["object"]}, {"plan", pj}, {"plan_ok", plan.ok}};
      if (plan.ok) {steps.push_back(st); rep["steps"] = steps; return true;}
      st["why"] = plan.why;
      // 목표: 물체 중심 g = (0.17, ±0.15), 긴 축이 팔 방향 th_g와 같게. 지금 로봇 기준 물체 C, 축 α.
      const double gx = 0.15, gyabs = 0.14;
      struct Cand {double side, psi, b, s, gy;};
      std::vector<Cand> cands;
      for (double side : {1.0, -1.0}) {
        if ((side_req == "left" && side < 0) || (side_req == "right" && side > 0)) {continue;}
        const double gy = side * gyabs, thg = std::atan2(gy, gx + 0.08);
        double psi = std::remainder(obj.axis - thg, M_PI);              // 긴 축은 180° 대칭: 작은 회전 쪽
        const double c = std::cos(psi), sn = std::sin(psi);
        const double px = obj.cx - (c * gx - sn * gy), py = obj.cy - (sn * gx + c * gy);   // 목표 로봇 위치(지금 로봇 기준)
        double s = 0, b = 0;
        if (std::abs(sn) > 0.05) {s = py / sn; b = s * c - px;} else {b = -px; s = 0;}
        const double b_min = std::abs(psi) < 0.25 ? 0.0 : std::max(0.0, 0.25 - obj.r_near);   // 작은 회전은 후진 생략
        if (b < b_min) {                                                              // 더 물러난 뒤 같은 방향으로 가장 가깝게
          b = b_min;
          s = (px + b) * c + py * sn;
        }
        cands.push_back({side, psi, b, s, gy});
      }
      if (cands.empty()) {rep["why"] = "no approach side"; rep["steps"] = steps; return false;}
      std::sort(cands.begin(), cands.end(), [&](const Cand & a, const Cand & b) {
        if (std::abs(obj.cy) > 0.05) {
          const bool sa = (a.side * obj.cy) > 0, sb = (b.side * obj.cy) > 0;
          if (sa != sb) {return sa;}   // 이미 한쪽에 있는 물체는 같은 쪽 유지(반대편 의자 쪽으로 돌지 않음)
        }
        return (std::abs(a.b) + std::abs(a.s)) < (std::abs(b.b) + std::abs(b.s));   // 총 주행 거리가 짧은 쪽 우선
      });
      const Cand cd = cands.front();
      st["maneuver"] = {{"side", cd.side > 0 ? "left" : "right"}, {"back_m", cd.b}, {"rotate_deg", cd.psi * 180 / M_PI}, {"forward_m", cd.s}};
      // 도착했을 때 물체 양 끝이 차체(앞판 x ≤ 0.069, |y| ≤ 0.133)·앞 마운트(x ≤ 0.172, |y| ≤ 0.087) 밖인지
      {
        const double c = std::cos(cd.psi), sn = std::sin(cd.psi);
        const double px = -cd.b + cd.s * c, py = cd.s * sn;
        bool clear = true;
        for (double e : {-0.5, 0.5}) {
          const double ex = obj.cx + e * obj.length * std::cos(obj.axis), ey = obj.cy + e * obj.length * std::sin(obj.axis);
          const double lx = c * (ex - px) + sn * (ey - py), ly = -sn * (ex - px) + c * (ey - py);
          if (lx < 0.069 + 0.015 && std::abs(ly) < 0.133 + 0.015) {clear = false;}   // 12-08: 앞 D435 마운트(0.172)는 지금 로봇에 없다(URDF)
        }
        st["object_clear_of_body"] = clear;
        if (!clear) {steps.push_back(st); rep["why"] = "approach would put object against the body"; rep["steps"] = steps; return false;}
      }
      if (std::abs(cd.b) > 0.55 || std::abs(cd.s) > 0.60) {steps.push_back(st); rep["why"] = "approach too long"; rep["steps"] = steps; return false;}
      const double rg = rear_gap();
      st["rear_gap_m"] = rg;
      if (cd.b > 0.005 && (rg < 0 || rg < cd.b + 0.10)) {steps.push_back(st); rep["why"] = "not enough room behind"; rep["steps"] = steps; return false;}
      event("APPROACH", "back " + std::to_string(cd.b).substr(0, 5) + " m, rotate " + std::to_string(cd.psi * 180 / M_PI).substr(0, 5) +
        " deg, forward " + std::to_string(cd.s).substr(0, 5) + " m (" + (cd.side > 0 ? "object to the left" : "object to the right") + ")");
      if (dry_run_ || no_drive_) {steps.push_back(st); rep["why"] = dry_run_ ? "dry_run: approach planned only" : "stop_after: approach planned only"; rep["steps"] = steps; return false;}
      const auto t0 = mnow();
      const Pose p0 = pose();
      if (cd.b > 0.005 && !drive_straight(-cd.b, 0.05)) {rep["why"] = "back up cancelled"; rep["steps"] = steps; return false;}
      if (std::abs(cd.psi) > 0.02 && !rotate_to(p0.yaw + cd.psi, 0.03)) {rep["why"] = "rotate cancelled"; rep["steps"] = steps; return false;}
      if (std::abs(cd.s) > 0.005 && !drive_straight(cd.s, 0.05)) {rep["why"] = "forward cancelled"; rep["steps"] = steps; return false;}
      const Pose p1 = pose();
      st["drive_s"] = std::round(std::chrono::duration<double>(mnow() - t0).count() * 1000) / 1000;
      st["odom_moved"] = {{"dx", p1.x - p0.x}, {"dy", p1.y - p0.y}, {"dyaw_deg", wrap(p1.yaw - p0.yaw) * 180 / M_PI}};
      steps.push_back(st);
      look_dir = std::atan2(cd.gy, gx + 0.08);                                   // 다음 측정은 팔을 물체 쪽으로
      expect = std::make_pair(gx, cd.gy);
    }
    rep["why"] = rep.value("why", std::string("approach did not converge"));
    rep["steps"] = steps;
    return false;
  }

  // 끼임 빠져나오기: /scan_filtered(자기 몸 뺀 라이다)로 앞판(0.18)·뒤판(−0.205) 너머 차체 폭(|y| 0.19) 통로의 빈 거리를 재서,
  // 더 트인 쪽으로 min(0.15, 빈 거리 − 0.05) m 곧게 간다(0.05 m/s, collision_monitor가 지킨다). 둘 다 0.08 m 안이면 포기.
  bool escape(json & rep)
  {
    sensor_msgs::msg::LaserScan::SharedPtr sc;
    {
      std::lock_guard<std::mutex> l(mu_);
      sc = scan_;
    }
    if (!sc) {rep["why"] = "no scan"; return false;}
    double fwd = 9, back = 9;
    for (size_t k = 0; k < sc->ranges.size(); ++k) {
      const double r = sc->ranges[k];
      if (!std::isfinite(r) || r < 0.05) {continue;}
      const double a = sc->angle_min + k * sc->angle_increment;
      const double x = -0.036 + r * std::cos(a), y = r * std::sin(a);    // base_link(라이다 −0.036, 0)
      if (std::abs(y) > 0.19) {continue;}
      if (x > 0.18) {fwd = std::min(fwd, x - 0.18);}
      if (x < -0.205) {back = std::min(back, -0.205 - x);}
    }
    rep["free_forward_m"] = fwd;
    rep["free_back_m"] = back;
    const bool go_fwd = fwd >= back;
    const double free = go_fwd ? fwd : back;
    if (free < 0.08) {rep["why"] = "boxed in"; event("NAV_ESCAPE", "boxed in (front " + std::to_string(fwd).substr(0, 4) + " m, back " +
      std::to_string(back).substr(0, 4) + " m)"); return false;}
    const double d = std::min(0.15, free - 0.05);
    event("NAV_ESCAPE", std::string(go_fwd ? "forward " : "back ") + std::to_string(d).substr(0, 4) + " m to get unstuck (front " +
      std::to_string(fwd).substr(0, 4) + " m, back " + std::to_string(back).substr(0, 4) + " m free)");
    travel();
    const bool ok = drive_straight(go_fwd ? d : -d, 0.05);
    rep["moved_m"] = go_fwd ? d : -d;
    return ok;
  }

  // 판정 결과는 can·bottle·carton만 받는다(빈 문자열 등은 none — 트윈에서 종류 빈 물체를 집으러 갔다)
  static std::string valid_kind(const std::string & k)
  {
    return (k == "can" || k == "bottle" || k == "carton") ? k : std::string("none");
  }

  // 다가갈 후보 추가(이미 아는 물체·후보와 pano_merge_m 안이면 무시). → 새로 넣었으면 1
  int add_pending(double x, double y, const std::string & from)
  {
    for (const auto & it : items_) {if (std::hypot(it.x - x, it.y - y) < 0.12) {return 0;}}
    for (const auto & pd : pending_) {if (std::hypot(pd.x - x, pd.y - y) < pano_merge_m_) {return 0;}}
    for (const auto & [t, xy] : bins_) {if (std::hypot(x - xy.first, y - xy.second) < 0.25) {return 0;}}
    pending_.push_back({x, y, 0, from});
    return 1;
  }

  // Nav2 주행 중(팔 lk): 손목 카메라 깊이로 앞 바닥 물체를 찾아 다가갈 후보로(판정은 안 함 — CPU 판정이 느리다)
  void drive_detect()
  {
    factrio_interfaces::msg::RgbdFrame::SharedPtr f;
    {
      std::lock_guard<std::mutex> l(mu_);
      if (rgbd_ && now_s() - rgbd_t_ < 0.5) {f = rgbd_;}
    }
    if (!f) {return;}
    json d;
    std::string why;
    std::vector<PanoCand> vc;
    detect_trash_depth(f, d, false, why, false, &vc, nullptr);
    const Pose p = pose();
    int n = 0;
    for (const auto & c : vc) {
      const double dist = std::hypot(c.it.x - p.x, c.it.y - p.y);
      if (dist > 0.30 && dist < 0.9) {n += add_pending(c.it.x, c.it.y, "drive");}
    }
    if (n) {event("DRIVE_DETECT", std::to_string(n) + " floor object(s) seen while driving -> to check");}
  }

  bool have_target(const std::vector<std::string> & kinds)
  {
    for (const auto & it : items_) {
      if (it.state == "floor" && it.result.empty() && !(it.kind == "bottle" && it.lying) &&
        (kinds.empty() || std::find(kinds.begin(), kinds.end(), it.kind) != kinds.end()))
      {
        return true;
      }
    }
    return false;
  }

  // 다가갈 후보를 가까운 순서로: 앞 rejudge_standoff_m까지 가서 팔을 그쪽으로 돌려 다시 판정. 찾는 종류가 나오면 true
  bool approach_pending(const std::vector<std::string> & kinds, json & rep)
  {
    json tried = json::array();
    for (int guard = 0; guard < 8 && !cancel_; ++guard) {
      const Pose p = pose();
      Pend * best = nullptr;
      double bd = 1e9;
      for (auto & pd : pending_) {
        if (pd.tries >= 2) {continue;}
        const double d = std::hypot(pd.x - p.x, pd.y - p.y);
        if (d < bd) {bd = d; best = &pd;}
      }
      if (!best) {break;}
      ++best->tries;
      const double tx = best->x, ty = best->y;
      json one = {{"odom", {tx, ty}}, {"from", best->from}, {"dist", bd}};
      event("CHECK_CANDIDATE", std::string("go look closer at a ") + best->from + " candidate (" + std::to_string(tx).substr(0, 5) + ", " +
        std::to_string(ty).substr(0, 5) + "), " + std::to_string(bd).substr(0, 4) + " m away");
      if (bd > rejudge_standoff_m_ + 0.15) {
        int es = 0;
        json nav;
        const auto r = navigate(tx, ty, rejudge_standoff_m_, es, nav);
        one["nav"] = r;
        if (r != "ok") {tried.push_back(one); continue;}
      }
      // 팔을 후보 쪽으로(멀면 HOME 자세, 가까우면 lk)
      const Pose q = pose();
      const double bx = std::cos(q.yaw) * (tx - q.x) + std::sin(q.yaw) * (ty - q.y);
      const double by = -std::sin(q.yaw) * (tx - q.x) + std::cos(q.yaw) * (ty - q.y);
      const double j1 = std::clamp(std::atan2(by, bx + 0.08), -3.05, 3.05);
      const double dd = std::hypot(bx + 0.08, by);
      namespace sf = factrio_brain_mission::safety;
      const sf::J look = dd > 0.42 ? sf::J{j1, -1.0, 0.7, 0.3} : sf::J{j1, sf::kLook[1], sf::kLook[2], sf::kLook[3]};
      bool hit = false;
      if (arm_to(look, 0.6)) {
        msleep(500ms);
        json d;
        const auto found = detect_trash(d, true, true);
        json fk = json::array();
        for (const auto & it : found) {
          merge(it);
          fk.push_back(it.kind);
          if (std::hypot(it.x - tx, it.y - ty) < 0.15) {hit = true;}
        }
        one["found"] = fk;
      } else {
        one["error"] = "arm blocked";
      }
      travel();
      // 다시 봤으면 후보에서 뺀다(종류가 나왔으면 items_에 합쳐졌다)
      pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
        [&](const Pend & x) {return std::hypot(x.x - tx, x.y - ty) < 1e-6;}), pending_.end());
      one["matched"] = hit;
      tried.push_back(one);
      if (have_target(kinds)) {rep["approached"] = tried; return true;}
    }
    rep["approached"] = tried;
    return have_target(kinds);
  }

  // 지도 기반 순찰 지점(오도메트리): /map의 빈 칸 중 벽에서 cover_clear_m 넘게 떨어진 칸에서 골라, 빈 바닥이
  // cover_radius_m 안에 드는 비율이 95%가 될 때까지(최대 cover_max_points) 욕심쟁이로 고른다. 가까운 순서로 정렬.
  std::vector<std::pair<double, double>> coverage_viewpoints(json & rep)
  {
    nav_msgs::msg::OccupancyGrid::SharedPtr m;
    {
      std::lock_guard<std::mutex> l(mu_);
      m = map_;
    }
    if (!m || m->info.width == 0) {rep["coverage"] = "no /map"; return {};}
    // 지도 → 오도메트리(tf_to_base와 같은 방식, 대상 프레임만 odom)
    const auto T = tf_to_base(m->header.frame_id.empty() ? "map" : m->header.frame_id, "odom");
    if (!T) {rep["coverage"] = "no map->odom tf"; return {};}
    const int W = m->info.width, H = m->info.height;
    const double res = m->info.resolution, ox = m->info.origin.position.x, oy = m->info.origin.position.y;
    cv::Mat freem(H, W, CV_8U, cv::Scalar(0));
    for (int j = 0; j < H; ++j) {for (int i = 0; i < W; ++i) {const int8_t v = m->data[j * W + i]; if (v >= 0 && v < 25) {freem.at<uchar>(j, i) = 255;}}}
    cv::Mat dist;
    cv::distanceTransform(freem, dist, cv::DIST_L2, 5);
    const int cs = std::max(1, static_cast<int>(std::round(0.15 / res))), fs = std::max(1, static_cast<int>(std::round(0.10 / res)));
    std::vector<std::pair<int, int>> cand, floor;
    for (int j = 0; j < H; j += cs) {for (int i = 0; i < W; i += cs) {if (dist.at<float>(j, i) * res >= cover_clear_m_) {cand.emplace_back(i, j);}}}
    for (int j = 0; j < H; j += fs) {for (int i = 0; i < W; i += fs) {if (freem.at<uchar>(j, i)) {floor.emplace_back(i, j);}}}
    if (cand.empty() || floor.empty()) {rep["coverage"] = "no free space"; return {};}
    const double r2 = std::pow(cover_radius_m_ / res, 2);
    std::vector<char> covered(floor.size(), 0);
    size_t ncov = 0;
    std::vector<std::pair<int, int>> chosen;
    while (static_cast<int>(chosen.size()) < cover_max_points_ && ncov < floor.size() * 0.95) {
      int bi = -1;
      size_t bgain = 0;
      for (size_t c = 0; c < cand.size(); ++c) {
        size_t g = 0;
        for (size_t f = 0; f < floor.size(); ++f) {
          if (!covered[f] && std::pow(floor[f].first - cand[c].first, 2) + std::pow(floor[f].second - cand[c].second, 2) <= r2) {++g;}
        }
        if (g > bgain) {bgain = g; bi = static_cast<int>(c);}
      }
      if (bi < 0) {break;}
      chosen.push_back(cand[bi]);
      for (size_t f = 0; f < floor.size(); ++f) {
        if (!covered[f] && std::pow(floor[f].first - cand[bi].first, 2) + std::pow(floor[f].second - cand[bi].second, 2) <= r2) {covered[f] = 1; ++ncov;}
      }
    }
    std::vector<std::pair<double, double>> pts;
    for (const auto & [i, j] : chosen) {
      const tf2::Vector3 o = (*T) * tf2::Vector3(ox + (i + 0.5) * res, oy + (j + 0.5) * res, 0);
      pts.emplace_back(o.x(), o.y());
    }
    // 가까운 순서(지금 자리에서 시작하는 최근접 이웃)
    std::vector<std::pair<double, double>> ordered;
    Pose c = pose();
    double cx = c.x, cy = c.y;
    while (!pts.empty()) {
      size_t k = 0;
      for (size_t a = 1; a < pts.size(); ++a) {
        if (std::hypot(pts[a].first - cx, pts[a].second - cy) < std::hypot(pts[k].first - cx, pts[k].second - cy)) {k = a;}
      }
      ordered.push_back(pts[k]);
      cx = pts[k].first; cy = pts[k].second;
      pts.erase(pts.begin() + k);
    }
    rep["coverage"] = {{"points", ordered.size()}, {"floor_covered", floor.empty() ? 0.0 : static_cast<double>(ncov) / floor.size()}};
    return ordered;
  }

  // 찾기: (1) 여기서 파노라마 (2) 먼 후보에 다가가 다시 판정 (3) 지도 기반 순찰 지점마다 파노라마(먼 단) + 다가가기.
  // 지도(/map)가 없으면 출발점 둘레 고리 순찰(patrol_points)로 대신한다.
  // 오도메트리 점 (x, y)를 /map에서 확인: 벽·칸막이·미지 영역에서 min_clear 이상 떨어져 있으면 그대로, 아니면
  // search_r 안에서 조건을 만족하는 가장 가까운 점. 지도·변환이 없으면 그대로, 찾지 못하면 nullopt.
  std::optional<std::pair<double, double>> clear_point(double x, double y, double min_clear, double search_r, json & rep)
  {
    nav_msgs::msg::OccupancyGrid::SharedPtr m;
    {
      std::lock_guard<std::mutex> l(mu_);
      m = map_;
    }
    if (!m || m->info.width == 0) {rep["clear"] = "no /map"; return std::make_pair(x, y);}
    const auto T = tf_to_base(m->header.frame_id.empty() ? "map" : m->header.frame_id, "odom");
    if (!T) {rep["clear"] = "no map->odom tf"; return std::make_pair(x, y);}
    const int W = m->info.width, H = m->info.height;
    const double res = m->info.resolution, ox = m->info.origin.position.x, oy = m->info.origin.position.y;
    cv::Mat freem(H, W, CV_8U, cv::Scalar(0));
    for (int j = 0; j < H; ++j) {for (int i = 0; i < W; ++i) {const int8_t v = m->data[j * W + i]; if (v >= 0 && v < 25) {freem.at<uchar>(j, i) = 255;}}}
    cv::Mat dist;
    cv::distanceTransform(freem, dist, cv::DIST_L2, 5);
    const tf2::Vector3 pm = T->inverse() * tf2::Vector3(x, y, 0);
    const int i0 = static_cast<int>(std::floor((pm.x() - ox) / res)), j0 = static_cast<int>(std::floor((pm.y() - oy) / res));
    const auto clear_at = [&](int i, int j) {return (i >= 0 && j >= 0 && i < W && j < H) ? dist.at<float>(j, i) * res : 0.0;};
    rep["clear_m"] = clear_at(i0, j0);
    if (clear_at(i0, j0) >= min_clear) {return std::make_pair(x, y);}
    const int R = static_cast<int>(std::ceil(search_r / res));
    int bi = -1, bj = -1;
    double bd = 1e9;
    for (int dj = -R; dj <= R; ++dj) {
      for (int di = -R; di <= R; ++di) {
        const double d = std::hypot(di, dj);
        if (d > R || d >= bd || clear_at(i0 + di, j0 + dj) < min_clear) {continue;}
        bd = d; bi = i0 + di; bj = j0 + dj;
      }
    }
    if (bi < 0) {rep["clear"] = "no clear point nearby"; return std::nullopt;}
    const tf2::Vector3 o = (*T) * tf2::Vector3(ox + (bi + 0.5) * res, oy + (bj + 0.5) * res, 0);
    rep["moved_m"] = bd * res;
    return std::make_pair(o.x(), o.y());
  }

  // 수거함 정면 방향을 지도의 벽으로: 수거함 중심 둘레 0.4 m의 점유 칸을 주성분 분석해 벽 방향을 구하고,
  // 그 수직 둘 중 태그 법선(hint)에 가까운 쪽을 정면으로 쓴다. 먼 데서 읽은 태그 법선은 12~37° 틀렸다(트윈).
  // 점유 칸이 직선 모양이 아니면(모서리 등) nullopt.
  std::optional<double> wall_normal(double tx, double ty, double hint_yaw, json & rep)
  {
    nav_msgs::msg::OccupancyGrid::SharedPtr m;
    {
      std::lock_guard<std::mutex> l(mu_);
      m = map_;
    }
    if (!m || m->info.width == 0) {rep["wall"] = "no /map"; return std::nullopt;}
    const auto T = tf_to_base(m->header.frame_id.empty() ? "map" : m->header.frame_id, "odom");
    if (!T) {rep["wall"] = "no map->odom tf"; return std::nullopt;}
    const int W = m->info.width, H = m->info.height;
    const double res = m->info.resolution, ox = m->info.origin.position.x, oy = m->info.origin.position.y;
    const tf2::Vector3 pm = T->inverse() * tf2::Vector3(tx, ty, 0);
    // 반경 0.4 m: 수거함 옆판(지도에 짧은 선으로 찍힘)들이 벽을 따라 퍼져 있어 주성분이 벽 방향이 된다(지도로 점검: 0~6° 오차)
    const int R = static_cast<int>(std::ceil(0.40 / res));
    const int i0 = static_cast<int>(std::floor((pm.x() - ox) / res)), j0 = static_cast<int>(std::floor((pm.y() - oy) / res));
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    int n = 0;
    for (int dj = -R; dj <= R; ++dj) {
      for (int di = -R; di <= R; ++di) {
        const int i = i0 + di, j = j0 + dj;
        if (i < 0 || j < 0 || i >= W || j >= H || std::hypot(di, dj) > R) {continue;}
        if (m->data[j * W + i] < 65) {continue;}
        const double x = ox + (i + 0.5) * res, y = oy + (j + 0.5) * res;
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; ++n;
      }
    }
    rep["wall_cells"] = n;
    if (n < 5) {rep["wall"] = "too few wall cells"; return std::nullopt;}
    const double mx = sx / n, my = sy / n;
    const double cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
    const double tr = cxx + cyy, det = cxx * cyy - cxy * cxy;
    const double l1 = 0.5 * tr + std::sqrt(std::max(0.0, 0.25 * tr * tr - det)), l2 = tr - l1;
    rep["wall_line_ratio"] = l2 > 1e-9 ? l1 / l2 : 1e9;
    if (l2 > 1e-9 && l1 / l2 < 4.0) {rep["wall"] = "not a straight wall"; return std::nullopt;}
    const double a_map = 0.5 * std::atan2(2 * cxy, cxx - cyy);             // 벽 방향(지도)
    const double rot = 2.0 * std::atan2(T->getRotation().z(), T->getRotation().w());   // 지도 → 오도메트리 회전
    double best = 0, bd = 1e9;
    for (const double c : {a_map + M_PI / 2, a_map - M_PI / 2}) {
      const double yo = wrap(c + rot);
      const double d = std::abs(wrap(yo - hint_yaw));
      if (d < bd) {bd = d; best = yo;}
    }
    rep["wall_normal_deg"] = best * 180 / M_PI;
    rep["tag_normal_deg"] = hint_yaw * 180 / M_PI;
    return best;
  }

  // 수거함 태그를 가까이서 다시 읽기: 팔을 수거함 쪽으로 HOME 자세(파노라마 먼 단과 같은 자세)로 돌려 손목 카메라로 읽는다.
  // 먼 데(1.5 m)서 읽은 태그는 옆으로 15 cm 틀려 정면 사전 자세가 칸막이 위에 잡혔다(트윈). 읽으면 bins_ 갱신, 법선은 누적.
  bool reread_bin_tag(int tag, json & rep)
  {
    namespace sf = factrio_brain_mission::safety;
    if (!bins_.count(tag) || dry_run_) {return false;}
    const auto [tx, ty] = bins_[tag];
    const Pose q = pose();
    const double bx = std::cos(q.yaw) * (tx - q.x) + std::sin(q.yaw) * (ty - q.y);
    const double by = -std::sin(q.yaw) * (tx - q.x) + std::cos(q.yaw) * (ty - q.y);
    const double j1 = std::clamp(std::atan2(by, bx + 0.08), -1.5, 1.5);
    bool ok = false;
    // 팔을 멈춘 채 최대 3장 읽어 평균. 법선은 이번에 읽은 것만(먼 데서 누적한 값은 12° 넘게 틀린 적이 있다)
    const auto n_before = bin_n_.count(tag) ? bin_n_[tag] : std::make_pair(0.0, 0.0);
    bin_n_[tag] = {0.0, 0.0};
    double sx = 0, sy = 0;
    int hits = 0;
    // 물체를 쥔 뒤에는 차체 카메라만(12-08 사용자 결정: 쥔 물체가 손목 시야를 가린다). 팔은 그대로, 차체를 태그 쪽으로 돌린다
    if (!holding_.empty()) {
      rep["camera"] = "body";
      rotate_to(q.yaw + std::atan2(by, bx), 0.03);
      msleep(600ms);
      for (int k = 0; k < 5 && hits < 3 && !cancel_; ++k) {
        json td;
        for (auto & [t, xy] : detect_tags(td)) {
          if (t == tag) {sx += xy.first; sy += xy.second; ++hits;}
        }
        msleep(250ms);
      }
    } else if (arm_to(sf::J{j1, -1.0, 0.7, 0.3}, 0.6)) {
      rep["camera"] = "wrist";
      msleep(500ms);
      for (int k = 0; k < 5 && hits < 3 && !cancel_; ++k) {
        auto f = fresh_rgbd(now_s() + 0.1, 2.0);
        if (!f) {continue;}
        json td;
        for (auto & [t, xy] : detect_tags_wrist(f, td)) {
          if (t == tag) {sx += xy.first; sy += xy.second; ++hits;}
        }
        msleep(200ms);
      }
    } else {
      rep["error"] = "arm blocked";
    }
    if (hits > 0) {
      const std::pair<double, double> xy{sx / hits, sy / hits};
      rep["shift_m"] = std::hypot(xy.first - tx, xy.second - ty);
      rep["tag"] = {xy.first, xy.second};
      rep["reads"] = hits;
      bins_[tag] = xy;
      ok = true;
    }
    if (!ok || std::hypot(bin_n_[tag].first, bin_n_[tag].second) < 0.5) {bin_n_[tag] = n_before;}
    travel();
    rep["ok"] = ok;
    return ok;
  }

  // 수거함 태그 찾기(든 채로): 제자리 먼 단 파노라마(장면마다 태그 읽기) → 없으면 순찰 지점마다 가서 먼 단 파노라마.
  // 트윈: 집기는 됐는데 캔 수거함(30)을 한 번도 못 봐서 바로 no_bin으로 끝났다.
  // 수거함 배치로 추정: 방향(법선)을 아는 다른 수거함 태그가 있으면, 마주 봤을 때 왼쪽→오른쪽 순서(bin_order)와
  // 간격(bin_spacing_m)으로 자리를 잡는다. 가까이 가서 태그를 다시 읽어(BIN_REREAD) 바로잡는다.
  // (트윈: 가운데에서 든 채 파노라마로 종이팩 수거함 태그만 보이고 캔 수거함은 순찰 지점 7곳을 돌아도 못 찾았다)
  bool predict_bin(int tag, json & info)
  {
    const auto it_t = std::find(bin_order_.begin(), bin_order_.end(), tag);
    if (it_t == bin_order_.end()) {return false;}
    for (const auto & [k, xy] : bins_) {
      if (k == tag || !bin_n_.count(k) || std::hypot(bin_n_[k].first, bin_n_[k].second) < 0.5) {continue;}
      const auto it_k = std::find(bin_order_.begin(), bin_order_.end(), k);
      if (it_k == bin_order_.end()) {continue;}
      const double nyaw = std::atan2(bin_n_[k].second, bin_n_[k].first);
      const double fx = -std::cos(nyaw), fy = -std::sin(nyaw);     // 수거함을 마주 보는 방향
      const double rx = fy, ry = -fx;                                // 그 오른쪽
      const int di = static_cast<int>(it_t - it_k);
      const std::pair<double, double> p{xy.first + di * bin_spacing_m_ * rx, xy.second + di * bin_spacing_m_ * ry};
      bins_[tag] = p;
      bin_n_[tag] = bin_n_[k];
      char b[160];
      std::snprintf(b, sizeof(b), "bin tag %d placed at (%.2f, %.2f) from tag %d and the bin layout (%+d x %.3f m); will re-read up close",
        tag, p.first, p.second, k, di, bin_spacing_m_);
      event("BIN_PREDICT", b);
      info["bin_predicted_from"] = k;
      return true;
    }
    return false;
  }

  // 아직 쥐고 있나: 쥐고 있으면 그리퍼가 물체 폭에서 멈추고(트윈 0.0085~0.014), 빈손이면 끝까지 닫히거나(-0.0075) 완전히 열려 있다(0.019)
  bool still_holding(json & rep)
  {
    double gq;
    {
      std::lock_guard<std::mutex> l(mu_);
      gq = grip_q_;
    }
    rep["gripper_m"] = gq;
    return gq > grip_empty_m_ && gq < (grip_open_ - 0.0015);
  }

  bool find_bin(int tag, json & info)
  {
    event("BIN_SEARCH", "bin tag " + std::to_string(tag) + " unknown; looking around while holding");
    if (predict_bin(tag, info)) {return true;}
    json steps = json::array();
    // 들고 있으면 팔을 휘두르는 파노라마 전에, 팔은 접은 채 차체를 45°씩 돌리며 차체 카메라로 태그를 찾는다
    // (트윈: 든 채로 순찰 지점마다 파노라마를 돌다 캔이 빠졌고, 빈손으로 수거함에 가 "넣음"으로 판단했다)
    if (!holding_.empty() && !dry_run_) {
      const Pose p0 = pose();
      for (int v = 0; v < 8 && !cancel_; ++v) {
        if (v) {rotate_to(p0.yaw + v * M_PI / 4, 0.05);}
        msleep(600ms);
        json d;
        for (auto & [t, xy] : detect_tags(d)) {bins_[t] = xy;}
        if (bins_.count(tag) || predict_bin(tag, info)) {
          steps.push_back({{"at", "base_turn"}, {"view", v}, {"found", true}});
          info["bin_search"] = steps;
          event("BIN_SEARCH", "found bin tag " + std::to_string(tag) + " by turning the base (view " + std::to_string(v) + ")");
          return true;
        }
      }
      steps.push_back({{"at", "base_turn"}, {"found", false}});
    }
    panorama_scan(true);
    steps.push_back({{"at", "here"}, {"found", bins_.count(tag) > 0}});
    if (!bins_.count(tag) && !cancel_ && predict_bin(tag, info)) {info["bin_search"] = steps; return true;}
    if (!bins_.count(tag) && !cancel_) {
      json cov;
      auto vps = coverage_viewpoints(cov);
      if (vps.empty()) {vps = patrol_points();}
      for (size_t k = 0; k < vps.size() && !cancel_ && !bins_.count(tag); ++k) {
        const auto [vx, vy] = vps[k];
        char b[96];
        std::snprintf(b, sizeof(b), "bin viewpoint %zu/%zu (%.2f, %.2f)", k + 1, vps.size(), vx, vy);
        event("BIN_SEARCH", b);
        int es = 0;
        json nav;
        const auto r = navigate(vx, vy, 0.0, es, nav);
        if (r == "ok") {panorama_scan(true);}
        steps.push_back({{"viewpoint", {vx, vy}}, {"nav", r}, {"found", bins_.count(tag) > 0}});
        if (!bins_.count(tag) && predict_bin(tag, info)) {break;}
      }
    }
    info["bin_search"] = steps;
    if (bins_.count(tag)) {event("BIN_SEARCH", "found bin tag " + std::to_string(tag));}
    return bins_.count(tag) > 0;
  }

  bool search_area(const std::vector<std::string> & kinds, json & rep)
  {
    json steps = json::array();
    json p0 = panorama_scan();
    steps.push_back({{"at", "here"}, {"judged", p0.value("judged", json::array()).size()}, {"queued", p0.value("queued_far", 0)}});
    if (have_target(kinds) || cancel_) {rep["steps"] = steps; return have_target(kinds);}
    json ap;
    if (approach_pending(kinds, ap)) {steps.push_back({{"approach", ap}}); rep["steps"] = steps; return true;}
    steps.push_back({{"approach", ap}});
    json cov;
    auto vps = coverage_viewpoints(cov);
    rep["coverage"] = cov;
    if (vps.empty()) {vps = patrol_points();}
    for (size_t k = 0; k < vps.size() && !cancel_; ++k) {
      const auto [vx, vy] = vps[k];
      char b[96];
      std::snprintf(b, sizeof(b), "viewpoint %zu/%zu (%.2f, %.2f)", k + 1, vps.size(), vx, vy);
      event("SEARCH", b);
      int es = 0;
      json nav;
      const auto r = navigate(vx, vy, 0.0, es, nav);
      json st = {{"viewpoint", {vx, vy}}, {"nav", r}};
      if (r == "ok") {
        json pv = panorama_scan(patrol_far_only_);
        st["judged"] = pv.value("judged", json::array()).size();
        st["queued"] = pv.value("queued_far", 0);
      }
      if (!have_target(kinds) && !cancel_) {json a2; approach_pending(kinds, a2); st["approach"] = a2;}
      steps.push_back(st);
      if (have_target(kinds)) {break;}
    }
    rep["steps"] = steps;
    rep["pending_left"] = pending_.size();
    return have_target(kinds);
  }

  // 파노라마 스캔(로봇은 제자리, 바퀴 안 돎): 모터 11(joint1)을 +pano_j1_max_deg → −pano_j1_max_deg로 먼 단(HOME 자세)에서,
  // 돌아오며 가까운 단(lk 자세)에서 pano_step_deg마다 손목 D435 프레임을 찍는다. 찍는 동안은 깊이 덩어리(후보)만 모으고
  // 판정은 안 보낸다. 다 돈 뒤 (1) 프레임을 각도 순으로 이어 붙인 파노라마 영상을 저장하고 (2) 여러 장에 겹친 후보를
  // 위치(pano_merge_m)로 하나로 합쳐, 화면 가운데에 가장 가깝게 찍힌 잘라 낸 영상으로 후보마다 한 번 /v1/classify에 보낸다.
  json panorama_scan(bool far_only = false)
  {
    namespace sf = factrio_brain_mission::safety;
    const double jmax = std::clamp(pano_j1_max_deg_ * M_PI / 180.0, 0.1, M_PI - 0.01);   // joint1 한계 ±π 바로 안쪽
    const double step = std::clamp(pano_step_deg_, 5.0, 90.0) * M_PI / 180.0;
    // 먼 단·가까운 단 자세(joint2~4). 12-08 사용자가 그리퍼캠으로 고른 자세를 먼 단으로 쓸 수 있게 파라미터로
    const std::vector<std::array<double, 3>> tiers{
      pano_far_pose_.size() == 3 ? std::array<double, 3>{pano_far_pose_[0], pano_far_pose_[1], pano_far_pose_[2]} :
      std::array<double, 3>{-1.0, 0.7, 0.3},
      pano_near_pose_.size() == 3 ? std::array<double, 3>{pano_near_pose_[0], pano_near_pose_[1], pano_near_pose_[2]} :
      std::array<double, 3>{sf::kLook[1], sf::kLook[2], sf::kLook[3]}};
    std::vector<double> js;
    for (double a = jmax; a > -jmax - 1e-6; a -= step) {js.push_back(a);}
    if (std::abs(js.back() + jmax) > 1e-3) {js.push_back(-jmax);}
    json rep, views = json::array();
    std::vector<PanoCand> cands;
    std::vector<std::vector<std::pair<double, cv::Mat>>> strips(tiers.size());
    const auto t0 = mnow();
    for (size_t ti = 0; ti < (far_only ? 1 : tiers.size()) && !cancel_; ++ti) {
      auto order = js;
      if (ti % 2) {std::reverse(order.begin(), order.end());}     // 먼 단은 +→−, 가까운 단은 돌아오며 −→+
      for (double j1 : order) {
        if (cancel_) {break;}
        const int deg = static_cast<int>(std::lround(j1 * 180 / M_PI));
        json v = {{"j1_deg", deg}, {"tier", ti ? "near" : "far"}};
        if (!arm_to({j1, tiers[ti][0], tiers[ti][1], tiers[ti][2]}, 0.5)) {v["error"] = "arm blocked"; views.push_back(v); continue;}
        msleep(std::chrono::milliseconds(pano_settle_ms_));
        auto f = fresh_rgbd(now_s() + 0.05, 1.5);
        if (!f) {v["error"] = "no fresh /rgbd/frame"; views.push_back(v); continue;}
        json d;
        std::string why;
        cv::Mat color;
        std::vector<PanoCand> vc;
        detect_trash_depth(f, d, false, why, true, &vc, &color);
        if (!why.empty()) {v["error"] = why;}
        if (ti == 0) {                                   // 먼 단: 같은 프레임에서 수거함 태그도 찾는다
          json td;
          for (auto & [t, xy] : detect_tags_wrist(f, td)) {
            if (!bins_.count(t)) {event("BIN_TAG", "panorama found bin tag " + std::to_string(t));}
            bins_[t] = xy;
            v["bin_tags"].push_back(t);
          }
        }
        for (auto & c : vc) {
          c.view = static_cast<int>(views.size());
          if (!color.empty()) {cv::rectangle(color, c.roi, cv::Scalar(0, 255, 255), 3);}
          cands.push_back(std::move(c));
        }
        if (!color.empty()) {
          cv::Mat small;
          cv::resize(color, small, cv::Size(), 160.0 / color.rows, 160.0 / color.rows, cv::INTER_AREA);
          cv::putText(small, std::to_string(deg), cv::Point(4, 18), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
          strips[ti].push_back({j1, small});
        }
        v["candidates"] = vc.size();
        {                                                // 진단: 버려진 덩어리도 이유와 함께 남긴다(작은 잡음은 빼고)
          json cl = json::array();
          for (const auto & c : d.value("clusters", json::array())) {if (c.value("n", 0) >= 8) {cl.push_back(c);}}
          v["clusters"] = cl;
        }
        views.push_back(v);
      }
    }
    const double sweep_s = std::chrono::duration<double>(mnow() - t0).count();
    travel();                                                    // 팔을 정면 lk로
    // (1) 파노라마 영상: 단마다 +180°(왼쪽) → −180°(오른쪽)로 이어 붙이고 위아래로 쌓는다
    std::vector<cv::Mat> rows;
    for (auto & st : strips) {
      if (st.empty()) {continue;}
      std::sort(st.begin(), st.end(), [](const auto & a, const auto & b) {return a.first > b.first;});
      std::vector<cv::Mat> ms;
      for (auto & [a, m] : st) {ms.push_back(m);}
      cv::Mat row;
      cv::hconcat(ms, row);
      rows.push_back(row);
    }
    if (!rows.empty()) {
      int w = 0;
      for (auto & r : rows) {w = std::max(w, r.cols);}
      for (auto & r : rows) {if (r.cols < w) {cv::copyMakeBorder(r, r, 0, 0, 0, w - r.cols, cv::BORDER_CONSTANT);}}
      cv::Mat pano;
      cv::vconcat(rows, pano);
      std::error_code ec;
      std::filesystem::create_directories(bag_dir_ + "/panorama", ec);
      const std::string path = bag_dir_ + "/panorama/pano_" + std::to_string(static_cast<long long>(now_s() * 1000)) + ".jpg";
      if (cv::imwrite(path, pano, {cv::IMWRITE_JPEG_QUALITY, 80})) {rep["image"] = path;}
      rep["image_size"] = {pano.cols, pano.rows};
    }
    // (2) 겹친 후보 합치기: 화면 가운데에 가까운 것부터 남긴다. 자기 몸(차체 둘레)·수거함 둘레는 판정하지 않고,
    //     judge_max_m보다 먼 후보는 판정 대신 "다가갈 후보"로 둔다(1 m 넘게 떨어진 작은 물체는 판정이 자주 틀린다)
    std::sort(cands.begin(), cands.end(), [](const PanoCand & a, const PanoCand & b) {return a.center_off < b.center_off;});
    const Pose here = pose();
    std::vector<const PanoCand *> uniq;
    int self_skip = 0, bin_skip = 0, queued = 0;
    for (const auto & c : cands) {
      bool dup = false;
      for (const auto * u : uniq) {if (std::hypot(c.it.x - u->it.x, c.it.y - u->it.y) < pano_merge_m_) {dup = true; break;}}
      if (dup) {continue;}
      const double d = std::hypot(c.it.x - here.x, c.it.y - here.y);
      if (d < 0.21) {++self_skip; continue;}   // 차체 밖 바로 옆 물체(0.25 m)는 후보로 남긴다
      bool near_bin = false;
      for (const auto & [t, xy] : bins_) {if (std::hypot(c.it.x - xy.first, c.it.y - xy.second) < 0.25) {near_bin = true;}}
      if (near_bin) {++bin_skip; continue;}
      if (d > judge_max_m_) {queued += add_pending(c.it.x, c.it.y, "panorama"); continue;}
      uniq.push_back(&c);
    }
    rep["skipped_self"] = self_skip;
    rep["skipped_bin"] = bin_skip;
    rep["queued_far"] = queued;
    // (3) 판정: 후보마다 한 번
    const auto tj = mnow();
    json judged = json::array();
    std::string desc;
    for (const auto * u : uniq) {
      if (cancel_) {break;}
      json r;
      std::string kind = "none";
      if (!dry_run_ && http("/v1/classify", json{{"jpeg_b64", b64(u->jpg)}}, r, 90)) {kind = valid_kind(r.value("kind", std::string("none")));}
      judged.push_back({{"odom", {u->it.x, u->it.y}}, {"view", u->view}, {"center_off", u->center_off}, {"kind", kind},
        {"scores", r.is_object() ? r.value("scores", json::object()) : json::object()}, {"height", u->it.height}, {"lying", u->it.lying}});
      if (kind == "none") {continue;}
      Item it = u->it;
      it.kind = kind;
      merge(it);
      char b[96];
      std::snprintf(b, sizeof(b), "%s(%.2f, %.2f)", kind.c_str(), it.x, it.y);
      desc += (desc.empty() ? "" : ", ") + std::string(b);
    }
    rep["views"] = views;
    rep["candidates"] = cands.size();
    rep["unique"] = uniq.size();
    rep["judged"] = judged;
    rep["sweep_s"] = std::round(sweep_s * 1000) / 1000;
    rep["judge_s"] = std::round(std::chrono::duration<double>(mnow() - tj).count() * 1000) / 1000;
    event("PANORAMA", std::to_string(views.size()) + " views in " + std::to_string(sweep_s).substr(0, 5) + " s, candidates " +
      std::to_string(cands.size()) + " -> " + std::to_string(uniq.size()) + " judged (self " + std::to_string(self_skip) + ", bin " +
      std::to_string(bin_skip) + ", far queued " + std::to_string(queued) + "): " + (desc.empty() ? "no trash" : desc) +
      (rep.contains("image") ? " | " + rep["image"].get<std::string>() : ""));
    // 잡기 전에는 손목 + 차체 두 카메라(12-08 사용자 결정): 손목 파노라마 뒤 차체 카메라 RGB(바닥 광선 교차 + 분류)로 앞쪽을 한 번 더
    if (holding_.empty() && !cancel_) {
      json bd;
      const auto body_items = detect_trash_rgb(bd, true, "body");
      int added = 0;
      for (const auto & it : body_items) {
        if (it.kind.empty() || it.kind == "none") {continue;}
        merge(it);
        ++added;
      }
      rep["body_cam"] = {{"items", added}, {"detail", bd}};
      if (added) {event("BODY_CAM", std::to_string(added) + " floor item(s) from the body camera merged into the map");}
    }
    refresh_floor_obs();   // 파노라마 뒤 가장 먼저: 찾은 물체를 지도(A* 장애물·Foxglove)에 올린다
    return rep;
  }

  // 팔 joint1 한 바퀴 스캔(로봇은 제자리): 먼 단(HOME 자세, 손목 카메라 30° 아래 0.24~1.9 m)과
  // 가까운 단(lk 자세, 70° 아래 0.05~0.34 m)에서 joint1 −175°~+155°를 30° 간격으로 보며 깊이 덩어리를 분류해 items_에 합친다.
  // 두 자세 모두 joint1 한 바퀴 동안 URDF(MoveIt) 기준 몸체·라이다와 23 mm 이상 떨어진다.
  json scan_around()
  {
    if (survey_mode_ == "panorama") {return panorama_scan()["views"];}
    namespace sf = factrio_brain_mission::safety;
    // 먼 단·가까운 단 자세(joint2~4). 12-08 사용자가 그리퍼캠으로 고른 자세를 먼 단으로 쓸 수 있게 파라미터로
    const std::vector<std::array<double, 3>> tiers{
      pano_far_pose_.size() == 3 ? std::array<double, 3>{pano_far_pose_[0], pano_far_pose_[1], pano_far_pose_[2]} :
      std::array<double, 3>{-1.0, 0.7, 0.3},
      pano_near_pose_.size() == 3 ? std::array<double, 3>{pano_near_pose_[0], pano_near_pose_[1], pano_near_pose_[2]} :
      std::array<double, 3>{sf::kLook[1], sf::kLook[2], sf::kLook[3]}};
    std::vector<double> js;
    for (int a = -175; a <= 175; a += 30) {js.push_back(a * M_PI / 180.0);}
    json views = json::array();
    for (size_t ti = 0; ti < tiers.size() && !cancel_; ++ti) {
      auto order = js;
      if (ti % 2) {std::reverse(order.begin(), order.end());}
      for (double j1 : order) {
        if (cancel_) {break;}
        const int deg = static_cast<int>(std::lround(j1 * 180 / M_PI));
        if (!arm_to({j1, tiers[ti][0], tiers[ti][1], tiers[ti][2]}, 0.6)) {
          views.push_back({{"j1_deg", deg}, {"tier", ti ? "near" : "far"}, {"error", "arm blocked"}});
          continue;
        }
        msleep(600ms);
        json d;
        const auto found = detect_trash(d, true, true);
        std::string desc;
        json fj = json::array();
        const Pose p = pose();
        for (const auto & f : found) {
          merge(f);
          const double bx = std::cos(p.yaw) * (f.x - p.x) + std::sin(p.yaw) * (f.y - p.y);
          const double by = -std::sin(p.yaw) * (f.x - p.x) + std::cos(p.yaw) * (f.y - p.y);
          char b[96];
          std::snprintf(b, sizeof(b), "%s(%.2f, %.2f)", f.kind.c_str(), bx, by);
          desc += (desc.empty() ? "" : ", ") + std::string(b);
          fj.push_back({{"kind", f.kind}, {"base", {bx, by}}, {"odom", {f.x, f.y}}, {"lying", f.lying}, {"height", f.height}});
        }
        int clusters = 0, none = 0;
        for (const auto & c : d.value("clusters", json::array())) {
          if (!c.value("skip", false)) {++clusters; if (c.value("kind", std::string()) == "none") {++none;}}
        }
        event("SCAN", std::string(ti ? "near " : "far ") + std::to_string(deg) + " deg: " + (desc.empty() ? "no trash" : desc) +
          " (objects " + std::to_string(clusters) + ", not trash " + std::to_string(none) + ", " + d.value("mode", std::string("?")) + ")");
        views.push_back({{"j1_deg", deg}, {"tier", ti ? "near" : "far"}, {"mode", d.value("mode", std::string())}, {"found", fj},
          {"objects", clusters}, {"not_trash", none}});
      }
    }
    travel();                                                    // 스캔 끝나면 팔을 정면 lk로
    refresh_floor_obs();   // 스캔 뒤 찾은 물체를 지도(A* 장애물·Foxglove)에 올린다
    return views;
  }

  // 대상 다시 재기: 팔을 물체 쪽으로 돌려(멀면 HOME 자세, 가까우면 lk) 전체 해상도 깊이 점으로 위치·긴 축·높이를 다시 잰다.
  // 스캔은 3 cm 칸 덩어리라 작은 물체의 축이 크게 틀릴 수 있다 → 틀린 축으로 옆 집기 자리를 잡으면 도착해서 다시 돌아야 한다.
  bool refine_target(Item & it, json & rep)
  {
    namespace sf = factrio_brain_mission::safety;
    const Pose p = pose();
    const double bx = std::cos(p.yaw) * (it.x - p.x) + std::sin(p.yaw) * (it.y - p.y);
    const double by = -std::sin(p.yaw) * (it.x - p.x) + std::cos(p.yaw) * (it.y - p.y);
    const double d = std::hypot(bx + 0.08, by);
    const double j1 = std::clamp(std::atan2(by, bx + 0.08), -3.05, 3.05);
    const sf::J q = d > 0.42 ? sf::J{j1, -1.0, 0.7, 0.3} : sf::J{j1, sf::kLook[1], sf::kLook[2], sf::kLook[3]};
    rep = {{"before", {{"base", {bx, by}}, {"axis_deg", it.axis * 180 / M_PI}}}, {"j1_deg", j1 * 180 / M_PI}, {"tier", d > 0.42 ? "far" : "near"}};
    if (!arm_to(q, 0.6)) {rep["why"] = "arm blocked"; return false;}
    msleep(500ms);
    auto f = fresh_rgbd(now_s() + 0.1, 2.0);
    if (!f) {rep["why"] = "no fresh /rgbd/frame"; return false;}
    cv::Mat depth = decode(f->depth.data, cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {rep["why"] = "depth decode failed"; return false;}
    const std::string frame = f->camera_info.header.frame_id.empty() ? "camera_color_optical_frame" : f->camera_info.header.frame_id;
    auto T = tf_to_base(frame);
    if (!T) {rep["why"] = "no tf " + frame; return false;}
    cv::Mat color = decode(f->color.data, cv::IMREAD_COLOR);
    const double sx = color.empty() ? 1.0 : static_cast<double>(depth.cols) / color.cols;
    const auto & K = f->camera_info.k;
    const double fx = K[0] * sx, fy = K[4] * sx, cx = K[2] * sx, cy = K[5] * sx;
    if (fx <= 0) {rep["why"] = "no intrinsics"; return false;}
    // 자기 몸은 뺀다: 차체 상자(스캔과 같음)와 그리퍼(link5 → end_effector_link 선분 둘레 6 cm)
    tf2::Vector3 g0(0, 0, -9), g1(0, 0, -9);
    if (auto a = tf_to_base("link5")) {g0 = a->getOrigin();}
    if (auto b = tf_to_base("end_effector_link")) {g1 = b->getOrigin() + (b->getOrigin() - g0) * 0.15;}
    auto near_gripper = [&](const tf2::Vector3 & q) {
        const tf2::Vector3 d = g1 - g0;
        const double L2 = d.length2();
        if (L2 < 1e-6) {return false;}
        const double t = std::clamp((q - g0).dot(d) / L2, 0.0, 1.0);
        return (q - (g0 + d * t)).length() < 0.06;
      };
    const Pose p2 = pose();
    const double tbx = std::cos(p2.yaw) * (it.x - p2.x) + std::sin(p2.yaw) * (it.y - p2.y);
    const double tby = -std::sin(p2.yaw) * (it.x - p2.x) + std::cos(p2.yaw) * (it.y - p2.y);
    double sxp = 0, syp = 0, zmax = 0;
    std::vector<std::pair<double, double>> pts;
    for (int v = 0; v < depth.rows; v += 2) {
      for (int u = 0; u < depth.cols; u += 2) {
        const uint16_t mm = depth.at<uint16_t>(v, u);
        if (mm < 110 || mm > 2000) {continue;}                     // D435 최소 거리 밑(손가락 등)은 버린다
        const double z = mm / 1000.0;
        const tf2::Vector3 pb = (*T) * tf2::Vector3((u - cx) / fx * z, (v - cy) / fy * z, z);
        if (pb.z() < 0.012 || pb.z() > 0.25 || std::hypot(pb.x() - tbx, pb.y() - tby) > 0.10) {continue;}
        if ((pb.x() > -0.23 && pb.x() < 0.185 && std::abs(pb.y()) < 0.175) || near_gripper(pb)) {continue;}
        pts.push_back({pb.x(), pb.y()});
        sxp += pb.x(); syp += pb.y(); zmax = std::max(zmax, pb.z());
      }
    }
    rep["points"] = pts.size();
    if (pts.size() < 40) {rep["why"] = "too few points near the target"; return false;}
    const double mx = sxp / pts.size(), my = syp / pts.size();
    double cxx = 0, cyy = 0, cxy = 0;
    for (auto & [x, y] : pts) {cxx += (x - mx) * (x - mx); cyy += (y - my) * (y - my); cxy += (x - mx) * (y - my);}
    const double a = 0.5 * std::atan2(2 * cxy, cxx - cyy);
    double lo = 1e9, hi = -1e9, wlo = 1e9, whi = -1e9;
    for (auto & [x, y] : pts) {
      const double s1 = (x - mx) * std::cos(a) + (y - my) * std::sin(a), s2 = -(x - mx) * std::sin(a) + (y - my) * std::cos(a);
      lo = std::min(lo, s1); hi = std::max(hi, s1); wlo = std::min(wlo, s2); whi = std::max(whi, s2);
    }
    it.x = p2.x + std::cos(p2.yaw) * mx - std::sin(p2.yaw) * my;
    it.y = p2.y + std::sin(p2.yaw) * mx + std::cos(p2.yaw) * my;
    it.axis = p2.yaw + a;
    it.height = zmax;
    it.lying = zmax < 0.075;
    rep["after"] = {{"base", {mx, my}}, {"axis_deg", it.axis * 180 / M_PI}, {"length", hi - lo}, {"width", whi - wlo}, {"height", zmax}};
    return true;
  }

  // Pre(qx,qy) → P(px,py)를 방향 psi로 곧게 갈 때 차체(앞판·앞 마운트 포함, 여유 3 cm)가 라이다 점에 닿지 않는지
  bool lane_clear(double qx, double qy, double px, double py, double psi)
  {
    const double t = now_s(), c = std::cos(psi), sn = std::sin(psi), m = 0.03;
    const double len = std::hypot(px - qx, py - qy);
    std::vector<std::pair<double, double>> hits;
    {
      std::lock_guard<std::mutex> l(grid_mu_);
      int i0, j0, i1, j1;
      cell(std::min(qx, px) - 0.5, std::min(qy, py) - 0.5, i0, j0);
      cell(std::max(qx, px) + 0.5, std::max(qy, py) + 0.5, i1, j1);
      for (int j = std::max(0, j0); j <= std::min(kN - 1, j1); ++j) {
        for (int i = std::max(0, i0); i <= std::min(kN - 1, i1); ++i) {
          if (t - hit_t_[j * kN + i] < memory_s_) {hits.push_back({(i - kN / 2 + 0.5) * kRes, (j - kN / 2 + 0.5) * kRes});}
        }
      }
    }
    for (double s = 0; s <= len + 1e-6; s += 0.02) {
      const double rx = qx + c * s, ry = qy + sn * s;
      for (const auto & [hx, hy] : hits) {
        const double lx = c * (hx - rx) + sn * (hy - ry), ly = -sn * (hx - rx) + c * (hy - ry);
        const bool body = lx > -0.205 - m && lx < 0.077 + m && std::abs(ly) < 0.153 + m;
        const bool mount = false;   // 12-08: 앞 D435 마운트(0.172)는 지금 로봇에 없다(URDF)
        if (body || mount) {return false;}
      }
    }
    return true;
  }

  // A* 어프로치: 물체(오도메트리 위치, 긴 축)를 팔 옆 집기 자리(0.17, ±0.15)에 두는 로봇 자세 P(방향 ψ)를 구하고,
  // 물체를 가상 장애물로 넣은 라이다 코스트맵에서 P 뒤 0.25 m(P_pre)까지 A* 주행 → ψ로 돌기 → 곧게 전진.
  bool approach_astar(const Item & it, json & rep, double & look_dir, double & side_out, int & estops, bool drive = true, bool front_perp = false)
  {
    // front_perp(차체 정면 = 긴 축과 나란히): 물체를 앞 0.20 m, 옆 0.11 m에. 실물 12-08: 정면(gy 0)이면 가까운 끝이 앞 카메라
    // 마운트(0.187 m)를 피하려고 0.26 m가 돼야 하는데, 누운 물체(바닥 2 cm)는 팔이 0.236 m까지만 닿아 IK가 늘 실패했다.
    // 옆으로 비키면 끝이 마운트 옆(|y| 0.102 m 밖)으로 지나가고 팔과 긴 축은 21°(허용 30°) 어긋난다.
    // 2차 수정(같은 날): 0.20/0.11은 팔 도달(0.236) 여유가 1.5 cm라 측정·주행 오차 3 cm에 넘쳤다 → 0.17/0.11(여유 4.3 cm).
    // 차체는 긴 축과 나란히에서 팔 쪽으로 thg/2(약 12°)만 돌려, 팔-긴 축 어긋남을 24°에서 12°로 줄인다(허용 30°).
    // 3차(같은 날): 차체를 thg/2 기울이면 가까운 끝이 옆으로 1.5 cm 들어와 마운트 여유(0.102)를 넘었다 → 옆 0.13 m
    const double gx = front_perp ? 0.17 : 0.17, gyabs = front_perp ? 0.13 : 0.15, pre = 0.25, len = 0.12;
    set_virtual({});
    refresh_floor_obs(std::make_pair(it.x, it.y));   // 목표 말고 다른 바닥 쓰레기는 피해서 간다
    {
      std::vector<std::pair<double, double>> v;
      for (double e : {-0.5, -0.25, 0.0, 0.25, 0.5}) {v.push_back({it.x + e * len * std::cos(it.axis), it.y + e * len * std::sin(it.axis)});}
      set_virtual(std::move(v));
    }
    // 물체 점이 0.31 m 안이면 A*의 첫 제자리 회전에 차체가 쓸 수 있다 → 진행 방향으로 곧게 벌린다(뒤 또는 앞)
    {
      const Pose pb = pose();
      const double need = 0.31;
      double s_back = 0, s_fwd = 0, dmin = 9;
      bool back_ok = true, fwd_ok = true;
      for (const auto & [vx, vy] : virtual_points()) {
        const double lx = std::cos(pb.yaw) * (vx - pb.x) + std::sin(pb.yaw) * (vy - pb.y);
        const double ly = -std::sin(pb.yaw) * (vx - pb.x) + std::cos(pb.yaw) * (vy - pb.y);
        dmin = std::min(dmin, std::hypot(lx, ly));
        if (std::abs(ly) >= need) {continue;}
        const double h = std::sqrt(need * need - ly * ly);
        if (lx < -0.05) {back_ok = false;}
        if (lx > 0.05) {fwd_ok = false;}
        s_back = std::max(s_back, h - lx);
        s_fwd = std::max(s_fwd, h + lx);
      }
      rep["start_clearance_m"] = dmin;
      if (dmin < need) {
        double mv = 0;
        if (back_ok && s_back <= 0.25 && rear_gap() >= s_back + 0.10) {mv = -(s_back + 0.02);}
        else if (fwd_ok && s_fwd <= 0.25 && !front_blocked(s_fwd + 0.05)) {mv = s_fwd + 0.02;}
        else {set_virtual({}); rep["why"] = "object too close to turn and no straight escape"; return false;}
        rep["escape_m"] = mv;
        event("APPROACH_ASTAR", "object " + std::to_string(dmin).substr(0, 4) + " m from the base center; straight " +
          std::to_string(mv).substr(0, 5) + " m first so turning cannot sweep it");
        if (drive && !dry_run_) {drive_straight(mv, 0.05);}
      }
    }
    const Pose p0 = pose();
    struct C {double side, psi, px, py, qx, qy, plen;};
    std::vector<C> cs;
    json cj = json::array();
    const std::vector<double> sides{1.0, -1.0};
    for (double side : sides) {
      for (double flip : {0.0, M_PI}) {
        const double thg = std::atan2(side * gyabs, gx + 0.08);
        const double psi = front_perp ? wrap(it.axis + flip - 0.5 * thg) : wrap(it.axis + flip - thg);
        const double c = std::cos(psi), sn = std::sin(psi);
        const double px = it.x - (c * gx - sn * side * gyabs), py = it.y - (sn * gx + c * side * gyabs);
        const double qx = px - pre * c, qy = py - pre * sn;
        // 도착했을 때 물체 양 끝이 차체·앞 마운트 밖인지(곧게 들어가는 동안 물체의 로봇 기준 y는 그대로)
        bool clear = true;
        for (double e : {-0.5, 0.5}) {
          const double ex = it.x + e * len * std::cos(it.axis), ey = it.y + e * len * std::sin(it.axis);
          const double lx = c * (ex - px) + sn * (ey - py), ly = -sn * (ex - px) + c * (ey - py);
          if (lx < 0.069 + 0.015 && std::abs(ly) < 0.133 + 0.015) {clear = false;}   // 12-08: 앞 D435 마운트(0.172)는 지금 로봇에 없다(URDF)
        }
        json one = {{"side", side > 0 ? "left" : "right"}, {"yaw_deg", psi * 180 / M_PI}, {"goal", {px, py}}, {"pre", {qx, qy}}, {"clear", clear}};
        if (clear && !lane_clear(qx, qy, px, py, psi)) {clear = false; one["why"] = "wall or obstacle in the straight-in lane";}
        else if (!clear) {one["why"] = "object end would be under the body";}
        one["clear"] = clear;
        if (clear) {
          const auto pts = plan(p0, qx, qy, 0.0);
          double plen = 0, lx0 = p0.x, ly0 = p0.y;
          for (auto & q : pts) {plen += std::hypot(q.first - lx0, q.second - ly0); lx0 = q.first; ly0 = q.second;}
          one["path_m"] = pts.empty() ? json() : json(plen);
          if (pts.empty()) {one["why"] = "no A* path through seen free space";}
          json pj = json::array();
          for (auto & q : pts) {pj.push_back({std::round(q.first * 1000) / 1000, std::round(q.second * 1000) / 1000});}
          one["path"] = pj;
          if (!pts.empty() || std::hypot(qx - p0.x, qy - p0.y) < 0.06) {cs.push_back({side, psi, px, py, qx, qy, plen});}
        }
        cj.push_back(one);
      }
    }
    rep["candidates"] = cj;
    if (cs.empty()) {set_virtual({}); rep["why"] = "no A* path to an approach pose"; return false;}
    std::sort(cs.begin(), cs.end(), [](const C & a, const C & b) {return a.plen < b.plen;});
    const C c = cs.front();
    rep["chosen"] = {{"side", c.side > 0 ? "left" : "right"}, {"yaw_deg", c.psi * 180 / M_PI}, {"pre", {c.qx, c.qy}}, {"goal", {c.px, c.py}},
      {"path_m", c.plen}};
    event("APPROACH_ASTAR", std::string("to pre-pose (") + std::to_string(c.qx).substr(0, 5) + ", " + std::to_string(c.qy).substr(0, 5) +
      ") path " + std::to_string(c.plen).substr(0, 4) + " m, then yaw " + std::to_string(c.psi * 180 / M_PI).substr(0, 6) +
      " deg and straight in (object on the " + (c.side > 0 ? "left" : "right") + ")");
    if (!drive) {set_virtual({}); rep["why"] = "plan only (stop_after=plan)"; return false;}
    // 팔은 이동 중 lk(정면)로
    travel();
    json nav;
    const auto t0 = mnow();
    // 실물 12-08: 준비 자세가 0.02 m 앞이면 navigate가 no_path로 170 s 기다렸다 → 가까우면 주행 계획 없이 바로 회전·직진
    const Pose pn = pose();
    const auto r = std::hypot(c.qx - pn.x, c.qy - pn.y) < 0.10 ? std::string("ok") : navigate(c.qx, c.qy, 0.0, estops, nav);
    rep["nav"] = nav;
    rep["nav_result"] = r;
    if (r != "ok") {set_virtual({}); rep["why"] = "A* navigation " + r; return false;}
    if (!dry_run_) {
      rotate_to(c.psi, 0.03);
      const Pose q = pose();
      const double d = (c.px - q.x) * std::cos(c.psi) + (c.py - q.y) * std::sin(c.psi);
      rep["final_straight_m"] = d;
      if (d > 0.45 || d < -0.10) {set_virtual({}); rep["why"] = "final straight distance out of range"; return false;}
      drive_straight(d, 0.04);
    }
    set_virtual({});
    const Pose q = pose();
    rep["drive_s"] = std::round(std::chrono::duration<double>(mnow() - t0).count() * 1000) / 1000;
    rep["final_pose_err"] = {{"dx", q.x - c.px}, {"dy", q.y - c.py}, {"dyaw_deg", wrap(q.yaw - c.psi) * 180 / M_PI}};
    look_dir = std::atan2(c.side * gyabs, gx + 0.08);
    side_out = c.side;
    return !dry_run_;
  }

  void on_pick_test(const std::string & data)
  {
    if (busy_.exchange(true)) {RCLCPP_WARN(get_logger(), "pick_test: busy"); return;}
    if (worker_.joinable()) {worker_.join();}
    cancel_ = false;
    worker_ = std::thread([this, data]() {
        try {
          pick_test(data);
        } catch (const std::exception & e) {
          event("ERROR", std::string("pick_test: ") + e.what());
        }
        busy_ = false;
      });
  }

  // 단계 시험(트윈): 미션과 같은 함수를 한 단계만 부른다. 결과는 /brain_mission/stage_result(JSON)와 STAGE_RESULT 이벤트.
  //   {"stage":"pick","rel":[앞,왼쪽],"kind":"can","lying":true}            집기 → 확인 → 앞에 내려놓기
  //   {"stage":"pick_place","rel":[..],"kind":"can","lying":true,"tag":30} 집기 → 수거함에 넣기
  //   {"stage":"judge","rel":[..]}                                          그 자리를 보고 판정만
  void on_stage_test(const std::string & data)
  {
    if (busy_.exchange(true)) {RCLCPP_WARN(get_logger(), "stage_test: busy"); return;}
    if (worker_.joinable()) {worker_.join();}
    cancel_ = false;
    worker_ = std::thread([this, data]() {
        json out;
        try {
          out = stage_test(data);
        } catch (const std::exception & e) {
          stop_base();
          out = {{"error", e.what()}};
        }
        event("STAGE_RESULT", out.dump());
        std_msgs::msg::String m;
        m.data = out.dump();
        stage_pub_->publish(m);
        busy_ = false;
      });
  }

  json stage_test(const std::string & data)
  {
    const json r = json::parse(data.empty() ? "{}" : data, nullptr, false);
    json out = {{"request", r}};
    if (r.is_discarded()) {out["error"] = "bad request"; return out;}
    const std::string st = r.value("stage", std::string("pick"));
    // 기억 지우기: 물체·후보·수거함(위치·방향)·들고 있는 것. S5 시험 사이, S4 수거함 찾기 시험용
    if (st == "reset" || r.value("forget_bins", false)) {
      bins_.clear();
      bin_n_.clear();
      if (st == "reset") {items_.clear(); pending_.clear(); holding_.clear(); explored_ = false;}
      event("STAGE_RESET", st == "reset" ? "forgot items, candidates and bins" : "forgot bins");
      if (st == "reset") {out["stage"] = "reset"; out["ok"] = true; return out;}
    }
    // 태그 측정(보정용): {"stage":"tags","goto":[x,y](오도메트리, 선택),"face_deg":0,"j1_deg":[-20,0,20]}
    //   그 자리에서 HOME 자세로 joint1마다 3장씩 손목 카메라로 태그를 읽어 위치(오도메트리)와 로봇·카메라 자세를 내보낸다
    if (st == "tags") {
      namespace sf = factrio_brain_mission::safety;
      const double tt0 = now_s();
      int es = 0;
      if (r.contains("goto")) {
        json nav;
        out["nav"] = navigate(r["goto"][0].get<double>(), r["goto"][1].get<double>(), 0.0, es, nav);
      }
      if (r.contains("face_deg")) {rotate_to(r["face_deg"].get<double>() * M_PI / 180, 0.02);}
      json reads = json::array();
      for (const auto & jd : r.value("j1_deg", json::array({0.0}))) {
        const double j1 = jd.get<double>() * M_PI / 180;
        if (!arm_to(sf::J{j1, -1.0, 0.7, 0.3}, 0.6)) {continue;}
        msleep(800ms);
        for (int k = 0; k < 3 && !cancel_; ++k) {
          auto f = fresh_rgbd(now_s() + 0.1, 2.0);
          if (!f) {continue;}
          json td;
          const auto tags = detect_tags_wrist(f, td);
          json cam;
          if (const auto T = tf_to_base(f->color.header.frame_id.empty() ? "camera_color_optical_frame" : f->color.header.frame_id, "odom")) {
            const auto o = T->getOrigin();
            cam = {o.x(), o.y(), o.z()};
          }
          for (const auto & [t, xy] : tags) {
            reads.push_back({{"j1_deg", jd}, {"k", k}, {"tag", t}, {"x", xy.first}, {"y", xy.second}, {"cam", cam}});
          }
          msleep(200ms);
        }
      }
      travel();
      const Pose q = pose();
      out["pose"] = {q.x, q.y, q.yaw};
      out["reads"] = reads;
      out["time_s"] = now_s() - tt0;
      return out;
    }
    if (!r.contains("rel")) {out["error"] = "bad request: rel"; return out;}
    run_id_ = stamp_now();
    const double t0 = now_s();
    const Pose p = pose();
    const double bx = r["rel"][0].get<double>(), by = r["rel"][1].get<double>();
    const double ix = p.x + std::cos(p.yaw) * bx - std::sin(p.yaw) * by, iy = p.y + std::sin(p.yaw) * bx + std::cos(p.yaw) * by;
    out["stage"] = st;
    if (st == "judge") {
      namespace sf = factrio_brain_mission::safety;
      const double j1 = std::clamp(std::atan2(by, bx + 0.08), -3.05, 3.05), dd = std::hypot(bx + 0.08, by);
      const sf::J look = dd > 0.42 ? sf::J{j1, -1.0, 0.7, 0.3} : sf::J{j1, sf::kLook[1], sf::kLook[2], sf::kLook[3]};
      json found = json::array();
      std::string kind = "none";
      double best = 1e9;
      if (arm_to(look, 0.6)) {
        msleep(500ms);
        json d;
        for (const auto & it : detect_trash(d, true, false)) {
          const double dist = std::hypot(it.x - ix, it.y - iy);
          found.push_back({{"kind", it.kind}, {"dist_m", dist}, {"lying", it.lying}, {"height", it.height}});
          if (dist < 0.15 && dist < best) {best = dist; kind = it.kind;}
        }
      } else {
        out["error"] = "arm blocked";
      }
      travel();
      out["kind"] = kind;
      out["found"] = found;
      out["time_s"] = now_s() - t0;
      return out;
    }
    // 집기 대상 하나만 둔다(이전 시험 물체는 지운다)
    items_.clear();
    holding_.clear();
    Item it;
    it.kind = r.value("kind", std::string("can"));
    it.x = ix;
    it.y = iy;
    it.lying = r.value("lying", true);
    it.height = it.lying ? 0.05 : 0.12;
    it.id = ++item_seq_;
    items_.push_back(it);
    Item & ref = items_.back();
    int att = 0, es = 0;
    json info;
    const std::string pr = pick_item(ref, info, att, es);
    out["pick"] = pr;
    out["attempts"] = att;
    out["kind_after"] = ref.kind;
    out["pick_time_s"] = now_s() - t0;
    if (pr == "ok" && st == "pick_place") {
      const int tag = r.value("tag", tag_for(ref.kind));
      json pinfo;
      const double t1 = now_s();
      const std::string pl = place_held(tag, pinfo, es, &ref);
      out["place"] = pl;
      out["place_info"] = pinfo.contains("front") ? pinfo["front"] : json();
      out["place_time_s"] = now_s() - t1;
    } else if (pr == "ok") {
      // 앞에 내려놓기: lk 자세(팔 앞 아래)에서 열고 물러난다
      arm_to(look_toward(0.0), 1.2);
      gripper(grip_open_);
      msleep(500ms);
      holding_.clear();
      travel();
      drive_straight(-0.15);
    }
    out["estops"] = es;
    out["time_s"] = now_s() - t0;
    return out;
  }

  void pick_test(const std::string & data)
  {
    namespace sf = factrio_brain_mission::safety;
    const json req = json::parse(data.empty() ? "{}" : data, nullptr, false);
    const json r0 = req.is_discarded() ? json::object() : req;
    std::vector<std::string> profiles{"linear", "quintic", "quintic_fast"};
    if (r0.contains("profiles")) {profiles = r0["profiles"].get<std::vector<std::string>>();}
    const bool place_back = r0.value("place_back", true);
    const double hold_s = r0.value("hold_s", 1.0);
    const bool approach = r0.value("approach", true);
    const bool scan = r0.value("scan", false);                  // 팔 한 바퀴 스캔 → A* 어프로치
    const std::string want_kind = r0.value("kind", std::string("carton"));
    const std::string stop_after = r0.value("stop_after", std::string());   // "scan" | "plan": 거기까지만(바퀴 안 움직임)
    const std::string side = r0.value("side", std::string("auto"));
    look_st_ = r0.value("look", std::string()) == "st";                  // "st": 첫 측정을 접힌 자세에서
    if (r0.contains("depth_pro2")) {use_depth_pro2_ = r0["depth_pro2"].get<bool>();}
    no_drive_ = !stop_after.empty();                                      // stop_after면 어프로치도 계획만
    const int lock_fd = ::open("/tmp/pa18-policy-motion.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
      if (lock_fd >= 0) {::close(lock_fd);}
      event("ERROR", "pick_test: another arm/wheel motion (st/jog) holds the lock");
      return;
    }
    const std::string saved = arm_profile_;
    run_id_ = stamp_now();
    // 1) 어프로치(한 번, 바퀴 + 측정). 팔 궤적은 이번에 고른 첫 방식으로.
    arm_profile_ = profiles.empty() ? saved : profiles.front();
    json ap = {{"run_id", run_id_}, {"kind", "approach"}, {"dry_run", dry_run_}, {"time", iso_now()}};
    double look_dir = r0.value("look_deg", 0.0) * M_PI / 180.0;
    FrontObject obj;
    GraspPlan plan;
    const auto ta = mnow();
    bool ok = false;
    if (scan) {
      // 스캔(로봇 제자리) → 대상 선택 → A* 어프로치 → 팔을 물체 쪽으로 돌려 다시 재고 집기 계획(필요하면 작은 보정)
      items_.clear();
      const auto ts = mnow();
      const json views = scan_around();
      ap["scan_s"] = std::round(std::chrono::duration<double>(mnow() - ts).count() * 1000) / 1000;
      ap["views"] = views;
      json seen = json::array();
      const Pose p = pose();
      Item * target = nullptr;
      double best = 1e9;
      std::vector<std::pair<double, Item *>> order;
      for (auto & it : items_) {
        const double d = std::hypot(it.x - p.x, it.y - p.y);
        seen.push_back({{"kind", it.kind}, {"odom", {it.x, it.y}}, {"dist", d}, {"lying", it.lying}, {"axis_deg", it.axis * 180 / M_PI}});
        if (want_kind == "any" || it.kind == want_kind) {order.push_back({d, &it});}
      }
      ap["seen"] = seen;
      // 가까운 순서로 보되, 옆 집기 자리에 들어갈 수 있는(직진 구간이 비고 A* 경로가 있는) 첫 물체를 고른다
      std::sort(order.begin(), order.end(), [](const auto & a, const auto & b) {return a.first < b.first;});
      json skipped = json::array();
      json refined = json::array();
      for (auto & [d, it] : order) {
        json rf;
        const bool rok = refine_target(*it, rf);
        rf["ok"] = rok;
        refined.push_back(rf);
        json chk;
        double ld = 0, sd = 1;
        int es = 0;
        approach_astar(*it, chk, ld, sd, es, false);
        if (chk.contains("chosen")) {target = it; best = d; break;}
        skipped.push_back({{"kind", it->kind}, {"odom", {it->x, it->y}}, {"why", chk.value("why", std::string())},
          {"candidates", chk.value("candidates", json::array())}});
      }
      if (!skipped.empty()) {ap["skipped"] = skipped;}
      ap["refined"] = refined;
      if (!target && !order.empty()) {
        ap["why"] = "no reachable approach pose for any of " + std::to_string(order.size()) + " " + want_kind + " (walls or corners)";
      }
      if (!target && !order.empty()) {
        ok = false;
      } else if (!target && stop_after != "scan") {
        // 스캔은 자기 몸이 찍히지 않게 차체·앞 마운트 영역을 뺀다 → 바로 앞에 붙은 물체(내려놓다 굴러온 캔 등)는 안 보인다.
        // 정면(lk)으로 한 번 더 보고, 있으면 기존 정면 어프로치(뒤로 → 돌기 → 앞으로)로 옆 집기 자리에 놓는다.
        // stop_after(plan)면 바퀴를 움직이는 정면 어프로치는 하지 않고 정면 측정·계획만(실물 12-07: 이 경로가 stop_after를
        // 무시하고 집기까지 가서 팔이 케이블 쪽으로 내려갔다)
        json fb;
        look_dir = 0.0;
        if (!stop_after.empty()) {
          json dbg, pj;
          arm_to(look_toward(0), 1.5);
          msleep(800ms);
          obj = front_object(dbg);
          plan = obj.ok ? plan_grasp(obj, pj) : GraspPlan{};
          fb = {{"detect", dbg}, {"plan", pj}, {"why", "stop_after " + stop_after + ": front look only, no drive"}};
          ok = false;
        } else {
          ok = approach_for_pick(fb, look_dir, obj, plan, side);
        }
        ap["front_fallback"] = fb;
        event("SCAN_TARGET", std::string("nothing in the scan; front look ") + (ok ? "found an object right ahead" : "found nothing"));
        if (!ok) {ap["why"] = "scan found no " + want_kind + "; front: " + fb.value("why", std::string("nothing"));}
      } else if (!target) {
        ap["why"] = "scan found no " + want_kind;
        ok = false;
      } else if (stop_after == "scan") {
        ap["target"] = {{"kind", target->kind}, {"odom", {target->x, target->y}}, {"axis_deg", target->axis * 180 / M_PI}};
        ap["why"] = "stop_after scan";
        ok = false;
      } else {
        ap["target"] = {{"kind", target->kind}, {"odom", {target->x, target->y}}, {"axis_deg", target->axis * 180 / M_PI}};
        event("SCAN_TARGET", target->kind + " at odom (" + std::to_string(target->x).substr(0, 5) + ", " + std::to_string(target->y).substr(0, 5) +
          "), " + std::to_string(best).substr(0, 4) + " m away");
        int estops = 0;
        double sd = 1.0;
        json aa;
        ok = approach_astar(*target, aa, look_dir, sd, estops, stop_after != "plan");
        ap["astar"] = aa;
        if (ok) {
          json fine;
          ok = approach_for_pick(fine, look_dir, obj, plan, side, std::make_pair(0.17, sd * 0.15));
          ap["fine"] = fine;
          if (!ok) {ap["why"] = fine.value("why", std::string("fine approach failed"));}
        } else {
          ap["why"] = aa.value("why", std::string("A* approach failed"));
        }
      }
    } else if (r0.value("front_astar", false)) {
      // lk로 찍고 물체 장축에 정면(라이다=2D바디캠) 수직으로 A* 어프로치 → 재측정 → 집기
      json dbg = json::object();
      const bool at_look = arm_to(look_toward(look_dir), 1.5);
      if (at_look) {
        msleep(600ms);
        obj = front_object(dbg);
      }
      ap["detect"] = dbg;
      if (!at_look) {   // 실물 12-08: 측정 자세로 못 가면 dbg가 null이라 value()가 예외(type_error.306)로 시험이 끝났다
        ok = false;
        ap["why"] = "front_astar: arm to look pose failed (ARM_BLOCKED)";
      } else if (!obj.ok) {
        ok = false;
        ap["why"] = "front_astar: " + dbg.value("error", std::string("no object"));
      } else {
        // 측정 → A* 정면 어프로치 → 다시 재기 → 집기 계획. 안 되면 새 측정으로 다시(최대 3번).
        // 실물 12-08: 첫 측정이 일부만 잡혀(길이 6 cm, 폭 6 cm) 축 69°를 믿고 들어갔다가, 도착해 보니 축이 팔과 68° 어긋났다.
        // 긴 쪽이 9 cm 미만이거나 짧은 쪽의 1.35배 미만이면 축을 믿지 않고 물체를 똑바로 보는 방향으로 다가가 다시 잰다.
        auto to_item = [&](const FrontObject & o, const Pose & pp, bool & axis_ok) {
            Item it;
            it.kind = "carton";
            it.x = pp.x + std::cos(pp.yaw) * o.cx - std::sin(pp.yaw) * o.cy;
            it.y = pp.y + std::sin(pp.yaw) * o.cx + std::cos(pp.yaw) * o.cy;
            axis_ok = o.length >= 0.09 && o.length >= 1.35 * o.width;
            it.axis = axis_ok ? wrap(pp.yaw + o.axis) : std::atan2(it.y - pp.y, it.x - pp.x);
            it.height = o.top - o.floor;
            it.lying = it.height < 0.075;
            return it;
          };
        FrontObject cur = obj;
        json tries = json::array();
        ok = false;
        if (get_parameter("front_straight").as_bool() && stop_after != "plan") {
          json fs = json::object();
          ok = front_straight(obj, plan, fs);
          ap["front_straight"] = fs;
          event("FRONT_STRAIGHT", std::string(ok ? "ok " : "failed ") + fs.dump().substr(0, 300));
          if (ok) {look_dir = 0.0; json d2; obj = front_object(d2); ok = obj.ok && (plan = plan_grasp(obj, d2)).ok;}
          if (!ok && obj.ok) {cur = obj;}
        }
        Pose pc = pose();
        for (int k = 0; k < 3 && !cancel_ && !ok; ++k) {
          bool axis_ok = false;
          const Item it = to_item(cur, pc, axis_ok);
          int estops = 0;
          double sd = 0.0;
          json aa = json::object();
          bool a_ok = approach_astar(it, aa, look_dir, sd, estops, stop_after != "plan", true);
          // 실물 12-08: 물체가 이미 앞 0.23 m에 거의 나란히 있으면 옆 자리로 도는 A* 길이 없다 → A* 없이 아래 제자리 보정으로 맞춘다
          if (!a_ok && stop_after != "plan" && !dry_run_ && cur.cx < 0.45 && std::abs(cur.cy) < 0.25 &&
            aa.value("why", std::string()).find("no A*") != std::string::npos)
          {
            sd = cur.cy >= 0 ? 1.0 : -1.0;
            look_dir = std::atan2(sd * 0.13, 0.25);
            aa["local_only"] = true;
            a_ok = true;
            event("FRONT_ASTAR", "object already close ahead; no A*, local correction only");
          }
          json t = {{"try", k}, {"axis_trusted", axis_ok}, {"astar", aa}};
          ap["astar"] = aa;
          if (!a_ok) {
            tries.push_back(t);
            ap["why"] = aa.is_object() ? aa.value("why", std::string("front_astar failed")) : std::string("front_astar failed");
            break;
          }
          arm_to(look_toward(look_dir), 1.5);   // 어프로치가 정한 물체 쪽 방향으로(옆 0.11 m에 세운다)
          msleep(600ms);
          json dbg2 = json::object(), pj2 = json::object();
          obj = front_object(dbg2);
          // 실물 12-08: 도착 후 옆 9~19 cm, 긴 축 -5~17°로 어긋나 겨우 닿았다(주행·측정 오차).
          // 다시 잰 값으로 제자리 보정: (1) 긴 축을 목표 각(thg/2)에 맞추게 회전 (2) 옆 오차가 3 cm 넘으면 뒤로 뺐다가 비스듬히 다시 들어간다.
          if (obj.ok && !dry_run_ && stop_after != "plan") {
            const double gxx = 0.17, gyy = 0.13;
            const double side = sd >= 0 ? 1.0 : -1.0;
            const double thg = std::atan2(side * gyy, gxx + 0.08);
            double ea = obj.axis - 0.5 * thg;
            while (ea > M_PI / 2) {ea -= M_PI;}
            while (ea < -M_PI / 2) {ea += M_PI;}
            json corr = {{"before", {{"cx", obj.cx}, {"cy", obj.cy}, {"axis_rel_deg", obj.axis * 180 / M_PI}}}, {"axis_err_deg", ea * 180 / M_PI}};
            const double cx1 = std::cos(ea) * obj.cx + std::sin(ea) * obj.cy, cy1 = -std::sin(ea) * obj.cx + std::cos(ea) * obj.cy;
            const double dy = cy1 - side * gyy;
            corr["lateral_err_m"] = dy;
            bool moved = false;
            if (std::abs(dy) > 0.03 && std::abs(dy) < 0.17) {
              const double back = std::max(0.0, 0.18 - (cx1 - gxx));
              if (back <= 0.0 || rear_gap() >= back + 0.10) {
                const Pose p1 = pose();
                const double yaw_goal = wrap(p1.yaw + ea);
                if (back > 0) {rotate_to(yaw_goal, 0.03); drive_straight(-back, 0.05);}
                const double fx = cx1 - gxx + back;   // 앞으로 가야 할 거리(보정 방향 기준)
                const double a = std::atan2(dy, fx);
                rotate_to(wrap(yaw_goal + a), 0.03);
                drive_straight(std::hypot(fx, dy), 0.05);
                rotate_to(yaw_goal, 0.03);
                moved = true;
                corr["sidestep"] = {{"back_m", back}, {"angle_deg", a * 180 / M_PI}, {"dist_m", std::hypot(fx, dy)}};
              } else {corr["skip"] = "no room behind";}
            } else if (std::abs(ea) > 0.10) {
              rotate_to(wrap(pose().yaw + ea), 0.03);
              moved = true;
            }
            if (moved) {
              event("FRONT_ASTAR_CORRECT", corr.dump());
              arm_to(look_toward(look_dir), 1.5);
              msleep(600ms);
              json dbg3 = json::object();
              const FrontObject o3 = front_object(dbg3);
              if (o3.ok) {obj = o3; dbg2 = dbg3;}
              corr["after"] = {{"cx", obj.cx}, {"cy", obj.cy}, {"axis_rel_deg", obj.axis * 180 / M_PI}};
            }
            t["correct"] = corr;
          }
          plan = obj.ok ? plan_grasp(obj, pj2) : GraspPlan{};
          t["post_detect"] = dbg2;
          t["plan"] = pj2;
          tries.push_back(t);
          ap["post_detect"] = dbg2;
          ap["plan"] = pj2;
          ok = obj.ok && plan.ok;
          if (ok) {break;}
          ap["why"] = obj.ok ? plan.why : dbg2.value("error", std::string("no object after astar"));
          if (!obj.ok || obj.length < 0.09) {break;}   // 새 측정도 믿을 만해야 다시 간다
          event("FRONT_ASTAR_RETRY", "try " + std::to_string(k + 2) + ": re-approach with the new measurement (" +
            ap["why"].get<std::string>() + ")");
          cur = obj;
          pc = pose();
        }
        ap["tries"] = tries;
      }
    } else if (approach) {
      ok = approach_for_pick(ap, look_dir, obj, plan, side);
    } else {
      json dbg, pj;
      ok = arm_to(look_toward(0), 1.5);
      msleep(800ms);
      obj = front_object(dbg);
      plan = plan_grasp(obj, pj);
      ok = ok && obj.ok && plan.ok;
      ap["detect"] = dbg;
      ap["plan"] = pj;
      if (!ok) {ap["why"] = plan.why;}
    }
    if (ok && !stop_after.empty()) {ok = false; ap["why"] = "stop_after " + stop_after + ": no pick";}   // 어느 경로든 집기 안 함
    ap["ok"] = ok;
    ap["approach_s"] = std::round(std::chrono::duration<double>(mnow() - ta).count() * 1000) / 1000;
    {
      std_msgs::msg::String m;
      m.data = ap.dump();
      pick_test_pub_->publish(m);
      std::ofstream(rag_dir_ + "/pick_tests.jsonl", std::ios::app) << ap.dump() << "\n";
    }
    event("PICK_TEST_DONE", std::string("approach ok=") + (ok ? "true" : "false (" + ap.value("why", std::string()) + ")") +
      " " + std::to_string(ap["approach_s"].get<double>()).substr(0, 5) + " s");
    // 2) 방식마다 같은 측정 자세에서 집기 → 들기 → 내려놓기 → 측정 자세
    for (size_t pi = 0; ok && pi < profiles.size() && !cancel_; ++pi) {
      const auto & prof = profiles[pi];
      arm_profile_ = prof;
      json res = {{"run_id", run_id_}, {"profile", prof}, {"dry_run", dry_run_}, {"time", iso_now()}, {"look_dir_deg", look_dir * 180 / M_PI}};
      json phases = json::array();
      auto t_all = mnow();
      bool rok = true;
      std::string why;
      arm_log_ = json::array();
      auto L = look_toward(look_dir);
      if (!arm_to(L, 1.5)) {why = "setup to look pose failed"; rok = false;}
      res["setup"] = arm_log_;
      if (rok && pi > 0) {                                                       // 내려놓은 뒤 다시 잰다
        msleep(800ms);
        json dbg, pj;
        obj = front_object(dbg, std::make_pair(obj.cx, obj.cy));
        plan = obj.ok ? plan_grasp(obj, pj) : GraspPlan{};
        res["detect"] = dbg;
        res["plan"] = pj;
        if (obj.ok && !plan.ok && (approach || scan)) {
          // 내려놓다가 굴렀거나 돌아갔다(누운 캔 등) → 작은 보정 주행으로 다시 옆 집기 자리에 놓는다
          json rap;
          const std::string pw = plan.why;
          const auto ta2 = mnow();
          const bool rok2 = approach_for_pick(rap, look_dir, obj, plan, side, std::make_pair(obj.cx, obj.cy));
          rap["s"] = std::round(std::chrono::duration<double>(mnow() - ta2).count() * 1000) / 1000;
          res["reapproach"] = rap;
          event("PICK_TEST", prof + " object moved after the last place (" + pw +
            "); re-approach " + (rok2 ? "ok" : "failed"));
          if (!rok2) {why = "re-approach failed: " + rap.value("why", std::string()); rok = false;}
        } else if (!obj.ok || !plan.ok) {why = "re-plan failed: " + (obj.ok ? plan.why : dbg.value("error", std::string())); rok = false;}
      }
      auto phase = [&](const std::string & name, const std::function<bool()> & fn) {
          if (!rok || cancel_) {return;}
          arm_log_ = json::array();
          const auto t0 = mnow();
          const bool r = fn();
          const double dt = std::chrono::duration<double>(mnow() - t0).count();
          phases.push_back({{"phase", name}, {"wall_s", std::round(dt * 1000) / 1000}, {"ok", r}, {"arm", arm_log_}});
          event("PICK_TEST", prof + " " + name + " " + std::to_string(dt).substr(0, 5) + " s" + (r ? "" : " FAILED"));
          if (!r) {rok = false; why = name + " failed";}
        };
      const auto t_cycle = mnow();
      double grip_closed_at = NAN;
      GripResult gr;
      bool holding = false;
      const int max_retries = std::clamp(r0.value("retries", 3), 1, 5);
      const std::pair<double, double> anchor{obj.cx, obj.cy};   // 첫 집기 목표(재시도는 이 근처 물체만)
      for (int attempt = 0; attempt < max_retries && !cancel_; ++attempt) {
        if (attempt > 0) {
          event("PICK_RETRY", "attempt " + std::to_string(attempt + 1) + "/" + std::to_string(max_retries) +
            " after (" + (why.empty() ? "not holding" : why) + "): returning to lk and re-looking");
          rok = true;
          why.clear();
          // 놓쳤을 때: 먼저 높게(lk) 들어 올린 뒤 그리퍼를 열고, 카메라로 다시 찍어 장축에 수직(팔 방향=장축)으로 정렬 어프로치
          arm_to(L, 1.5);
          gripper(grip_open_);
          msleep(600ms);
          json rdbg, rpj;
          obj = front_object(rdbg, std::make_optional(anchor));
          // 12-08 실물: 재측정 실패 뒤 다음 재시도가 왼쪽 39°의 엉뚱한 물체를 집으러 갔다 → 처음 목표에서 6 cm 넘으면 멈춘다
          if (obj.ok && std::hypot(obj.cx - anchor.first, obj.cy - anchor.second) > 0.06) {
            why = "re-measured object is not the first target (moved > 6 cm); stopping retries";
            rok = false;
            event("PICK_RETRY", why);
            break;
          }
          plan = obj.ok ? plan_grasp(obj, rpj) : GraspPlan{};
          const bool need_align = obj.ok && (!plan.ok || plan.axis_off > 12.0 * M_PI / 180.0);
          if (need_align && (approach || scan)) {
            json rap;
            if (!approach_for_pick(rap, look_dir, obj, plan, side, std::make_pair(obj.cx, obj.cy))) {
              why = "retry re-approach failed"; rok = false; continue;
            }
            L = look_toward(look_dir);
          } else if (!obj.ok || !plan.ok) {
            why = "retry re-plan failed: " + (obj.ok ? plan.why : rdbg.value("error", std::string()));
            rok = false;
            continue;
          }
        }
        phase("open_gripper", [&] {gripper(grip_open_); return true;});
        phase("to_pregrasp", [&] {return arm_to(plan.qp, 1.5, false, std::max(grasp_pre_s_, 1.6));});
        phase("descend", [&] {return arm_to(plan.qg, 1.5, true, std::max(grasp_desc_s_, 1.0));});
        gr = GripResult{};
        {   // 닫기 직전 손목 사진(빈손이면 손가락이 어디서 닫혔는지 본다)
          const std::string jp = rag_dir_ + "/grasp_" + std::to_string(static_cast<long long>(now_s())) + "_pre.jpg";
          if (save_wrist_jpeg(jp)) {event("GRASP_IMG", jp);}
        }
        phase("close_gripper", [&] {gr = gripper_close_gentle(); grip_closed_at = gr.final_pos; return true;});
        holding = gr.holding;
        phase("lift", [&] {return arm_to(plan.qp, 1.5, true, std::max(grasp_lift_s_, 1.0));});
        // 12-08 실물: 종이팩을 꽉 쥐어도 그리퍼 위치가 빈손과 같아(-0.0074 vs -0.0069) 위치로는 못 가른다
        //   → dr 높이로 들어 손목 카메라로 본다: 사진 아래쪽에 물체 색(채도 높음·흰색) 화소 비율이 hold_vis_frac 이상이면 쥔 것
        if (rok && get_parameter("hold_vis").as_bool()) {
          phase("to_dr_check", [&] {
            const factrio_brain_mission::Joints qdr{plan.qp[0], -0.5246, 0.0230, 1.2763};
            return arm_to(qdr, 1.5, true, 1.0);
          });
          msleep(400ms);
          json vd;
          const double frac = wrist_object_frac(vd);
          const std::string jp = rag_dir_ + "/grasp_" + std::to_string(static_cast<long long>(now_s())) + "_held.jpg";
          save_wrist_jpeg(jp);
          const bool vis = frac >= get_parameter("hold_vis_frac").as_double();
          res["hold_vis"] = {{"frac", frac}, {"holding", vis}, {"img", jp}, {"gripper_holding", holding}};
          event("GRASP_VIS", "object pixels " + std::to_string(frac).substr(0, 5) + " -> " + (vis ? "holding" : "empty") +
            " (gripper said " + (holding ? "holding" : "empty") + "), " + jp);
          if (frac >= 0) {holding = vis;}
        }
        if (rok && holding) {break;}
      }
      res["gripper_closed_m"] = std::isfinite(grip_closed_at) ? json(grip_closed_at) : json();
      res["gripper_contact"] = {{"contact", gr.contact}, {"pos", std::isfinite(gr.contact_pos) ? json(gr.contact_pos) : json()},
        {"t_s", std::isfinite(gr.t_contact) ? json(gr.t_contact) : json()}};
      res["holding"] = holding;
      const double t_pick = std::chrono::duration<double>(mnow() - t_cycle).count();
      phase("hold", [&] {sleep_for_s(hold_s); return true;});
      const auto t_place0 = mnow();
      if (r0.value("throw", false) && rok && holding) {
        phase("throw", [&] {
          // 정면 오버헤드 와인드업 → 고속 5차 스윙 + 스냅 오픈 투척
          const std::array<double, 4> qw = {0.0, -1.35, 0.25, -0.45};
          const std::array<double, 4> qe = {0.0, 0.45, -0.50, -0.50};
          // 12-08 실물: 이 와인드업에서 그리퍼가 차체 뒤 전원 단자를 뜯었다 → 경로 검사를 통과 못 하면 던지지 않는다
          {
            namespace sf = factrio_brain_mission::safety;
            const sf::J jw{qw[0], qw[1], qw[2], qw[3]}, je{qe[0], qe[1], qe[2], qe[3]};
            if (!sf::pose_clear(jw, chk(false)) || !sf::safe_segment(arm_ref_, jw, chk(false)) || !sf::safe_segment(jw, je, chk(false))) {
              event("ARM_BLOCKED", "throw windup/swing goes behind the body; not sent");
              return false;
            }
          }
          {
            trajectory_msgs::msg::JointTrajectory tw;
            tw.joint_names = {"joint1", "joint2", "joint3", "joint4"};
            trajectory_msgs::msg::JointTrajectoryPoint pw;
            pw.positions = {qw[0], qw[1], qw[2], qw[3]};
            pw.velocities = {0.0, 0.0, 0.0, 0.0};
            pw.time_from_start = rclcpp::Duration::from_seconds(1.0);
            tw.points.push_back(pw);
            arm_pub_->publish(tw);
            msleep(1100ms);
          }
          const double t_sw = r0.value("throw_s", 0.35);
          const double rel_frac = r0.value("throw_rel", 0.55);
          trajectory_msgs::msg::JointTrajectory ts;
          ts.joint_names = {"joint1", "joint2", "joint3", "joint4"};
          constexpr int kPts = 12;
          for (int i = 1; i <= kPts; ++i) {
            const double st = static_cast<double>(i) / kPts;
            const double u = st * st * st * (10.0 - 15.0 * st + 6.0 * st * st);
            const double du = 30.0 * st * st * (1.0 - 2.0 * st + st * st) / std::max(0.10, t_sw);
            trajectory_msgs::msg::JointTrajectoryPoint pt;
            pt.positions.resize(4); pt.velocities.resize(4);
            for (int j = 0; j < 4; ++j) {
              pt.positions[j] = qw[j] + (qe[j] - qw[j]) * u;
              pt.velocities[j] = (i == kPts) ? 0.0 : (qe[j] - qw[j]) * du;
            }
            pt.time_from_start = rclcpp::Duration::from_seconds(st * t_sw);
            ts.points.push_back(pt);
          }
          const auto sw0 = mnow();
          arm_pub_->publish(ts);
          bool opened = false;
          while (!cancel_) {
            const double el = std::chrono::duration<double>(mnow() - sw0).count();
            if (!opened && el >= rel_frac * t_sw) {
              trajectory_msgs::msg::JointTrajectory tg;
              tg.joint_names = {"gripper_left_joint"};
              trajectory_msgs::msg::JointTrajectoryPoint pg;
              pg.positions = {grip_open_};
              pg.time_from_start = rclcpp::Duration::from_seconds(0.04);
              tg.points.push_back(pg);
              grip_pub_->publish(tg);
              opened = true;
            }
            if (el >= t_sw + 0.20) {break;}
            msleep(4ms);
          }
          if (!opened) {gripper(grip_open_, 0.05);}
          msleep(500ms);
          arm_ref_ = {qe[0], qe[1], qe[2], qe[3]};
          return true;
        });
      } else if (place_back) {
        phase("lower", [&] {return arm_to(plan.qg, 1.5, true);});
        phase("release", [&] {gripper(grip_open_); return true;});
        phase("retreat", [&] {return arm_to(plan.qp, 1.5, true);});
      }
      phase("to_look", [&] {return arm_to(L, 1.5);});
      const double t_place = std::chrono::duration<double>(mnow() - t_place0).count();
      res["phases"] = phases;
      res["ok"] = rok;
      res["why"] = why;
      res["pitch"] = plan.pitch;
      res["pick_s"] = std::round(t_pick * 1000) / 1000;
      res["place_s"] = std::round(t_place * 1000) / 1000;
      res["total_s"] = std::round(std::chrono::duration<double>(mnow() - t_all).count() * 1000) / 1000;
      std_msgs::msg::String m;
      m.data = res.dump();
      pick_test_pub_->publish(m);
      std::ofstream(rag_dir_ + "/pick_tests.jsonl", std::ios::app) << res.dump() << "\n";
      event("PICK_TEST_DONE", prof + " ok=" + (rok ? std::string("true") : "false (" + why + ")") + " pick " +
        std::to_string(t_pick).substr(0, 5) + " s, place " + std::to_string(t_place).substr(0, 5) + " s, holding=" +
        (holding ? "true" : "false"));
      if (!rok) {break;}
    }
    arm_profile_ = saved;
    ::close(lock_fd);
  }

  // ---------------------------------------------------------------- 명령 → 두뇌 고리
  static bool stop_words(const std::string & t)
  {
    for (const char * w : {"멈춰", "멈추", "정지", "그만", "스톱"}) {
      if (t.find(w) != std::string::npos) {return true;}
    }
    return false;
  }

  void on_instruction(const std::string & text)
  {
    RCLCPP_INFO(get_logger(), "[USER] %s", text.c_str());
    if (stop_words(text)) {
      cancel_ = true;
      stop_base();
      reply("멈출게요.");
      return;
    }
    if (busy_.exchange(true)) {
      reply("지금 하던 일이 끝난 뒤에 다시 말씀해 주세요.");
      return;
    }
    if (worker_.joinable()) {worker_.join();}
    cancel_ = false;
    worker_ = std::thread([this, text]() {
        run_id_ = stamp_now();
        instruction_ = text;
        drain_injected();
        json steps = json::array();
        // 작업 중 예외로 노드가 통째로 죽지 않게(트윈: 분리수거 중 std::bad_alloc으로 종료) — 단계와 내용을 남기고 멈춘다
        try {
        for (int turn = 0; turn < max_turns_ && !cancel_; ++turn) {
          json r;
          if (!http("/v1/turn", json{{"message", text}, {"facts", facts()}, {"steps", steps}}, r)) {
            reply("두뇌 서버에 연결하지 못했어요(" + url_ + ").");
            break;
          }
          const json a = r.value("action", json::object());
          const std::string act = a.value("do", std::string("answer"));
          const bool continuous = a.value("continuous", false);
          const bool want_bag = a.value("record_bag", false) || record_bag_param_;
          event("BRAIN", "do=" + act + " kinds=" + a.value("kinds", json::array()).dump() + " place=" + a.value("place", std::string()) +
            " continuous=" + (continuous ? "true" : "false") + " record_bag=" + (want_bag ? "true" : "false") +
            " thought=" + a.value("thought", std::string()));
          if (act == "answer" || act == "ask") {reply(a.value("say", std::string())); break;}
          if (!a.value("say", std::string()).empty() && turn == 0) {reply(a.value("say", std::string()));}
          if (want_bag) {start_bag();}
          json res = skill(a);
          event("SKILL_DONE", act + " ok=" + (res.value("ok", false) ? std::string("true") : std::string("false")) +
            " reason=" + (res["reason"].is_null() ? std::string("-") : res["reason"].get<std::string>()));
          steps.push_back({{"do", act}, {"kinds", a.value("kinds", json::array())}, {"bin", a.value("bin", std::string("auto"))},
            {"place", a.value("place", std::string("none"))}, {"result", res}});
          if (continuous) {                                     // 연속 모드는 멈춰(또는 횟수 끝)로 끝난다: 결과만 알린다
            const json d = res.value("data", json::object());
            std::map<std::string, int> cnt;
            for (auto & k : d.value("in_bins", json::array())) {cnt[k.get<std::string>()]++;}
            std::string t = "연속 분리수거를 마쳤어요. 수거함에 넣은 것 " + std::to_string(d.value("placed", 0)) + "개";
            static const std::map<std::string, std::string> ko{{"can", "캔"}, {"bottle", "페트병"}, {"carton", "종이팩"}};
            std::string parts;
            for (auto & [k, n] : cnt) {parts += (parts.empty() ? "" : ", ") + (ko.count(k) ? ko.at(k) : k) + " " + std::to_string(n);}
            t += parts.empty() ? "." : "(" + parts + ").";
            t += " 집기 기록 " + std::to_string(d.value("rag_records", 0)) + "건";
            if (!d.value("bag", std::string()).empty()) {t += ", bag: " + d.value("bag", std::string());}
            t += dry_run_ ? " (시험 모드라 실제로 움직이지는 않았어요.)" : ".";
            reply(t);
            break;
          }
        }
        } catch (const std::exception & e) {
          stop_base();
          event("WORKER_EXCEPTION", std::string(e.what()) + " during " + current_skill_);
          reply("작업 중 오류가 나서 멈췄어요(" + std::string(e.what()) + ", " + current_skill_ + ").");
        }
        if (cancel_) {stop_base(); event("CANCELLED", "stopped by user");}
        stop_bag(cancel_ ? "cancelled" : "mission end");
        busy_ = false;
      });
  }

  // ---------------------------------------------------------------- 멤버
  std::string url_, run_id_;
  bool dry_run_{true};
  double memory_s_, inflate_m_, vmax_, wmax_, stop_m_, wait_s_, tag_m_;
  int max_turns_{8};
  double grasp_x_, approach_m_, grip_open_, grip_closed_, hold_margin_, place_x_, place_z_, bin_gap_m_, arm_vel_;
  factrio_brain_mission::ArmIk ik_;
  std::array<double, 4> q_{{0, 0, 0, 0}}, qd_{{0, 0, 0, 0}}, eff_{{0, 0, 0, 0}};
  double grip_eff_{0};
  bool enable_rag_throw_{true};
  factrio_brain_mission::safety::J arm_ref_{factrio_brain_mission::safety::kRest};
  bool look_st_{false}, no_drive_{false};
  std::string arm_profile_{"quintic"};
  double arm_fast_vel_{0.8}, arm_acc_{1.0}, settle_tol_{0.03};
  bool cam_box_check_{true};
  std::string survey_mode_{"panorama"}, sort_approach_{"astar_side"};
  std::string current_skill_;
  double nav_stuck_s_{4.0};
  double can_max_len_m_{0.17};
  double bbox_max_shift_m_{0.12};
  double bin_spacing_m_{0.486};
  double tag_range_scale_{0.965};
  double grip_empty_m_{0.003};
  int floor_empty_frames_{3};     // detect_floor_blobs 연속 빈 프레임 임계(1이면 즉시)
  int floor_empty_streak_{0};     // RGB 바닥 덩어리 연속 빈 횟수(물체 보이면 0)
  std::vector<int> bin_order_;
  double bin_clear_m_{0.17};
  double bin_reread_m_{1.2};
  double grasp_lying_frac_{0.65};
  double pano_j1_max_deg_{180.0}, pano_step_deg_{30.0}, pano_merge_m_{0.10};
  double judge_max_m_{0.8}, rejudge_standoff_m_{0.5}, cover_radius_m_{0.6}, cover_clear_m_{0.30}, drive_detect_s_{1.0};
  int cover_max_points_{12};
  bool patrol_far_only_{true};
  struct Pend {double x{0}, y{0}; int tries{0}; std::string from;};
  std::vector<Pend> pending_;                 // 멀어서 판정 못 한 바닥 후보(오도메트리) — 다가가서 다시 판정
  nav_msgs::msg::OccupancyGrid::SharedPtr map_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  int pano_settle_ms_{400};
  double grip_close_s_{1.5}, grip_contact_lag_{0.003}, grip_squeeze_{0.0015};
  double grasp_pre_s_{0.51}, grasp_desc_s_{0.65}, grasp_lift_s_{0.56}, grasp_vel_cap_{3.0}, grasp_acc_cap_{12.0};
  double grasp_back_m_{0.057}, grasp_pitch_lying_{1.41}, grasp_pitch_stand_{0.63}, grasp_stand_frac_{0.53};
  std::mutex virt_mu_;
  std::vector<std::pair<double, double>> virt_obs_;            // A*에 넣는 가상 장애물(오도메트리) — 라이다에 안 잡히는 집을 물체
  json arm_log_ = json::array();
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr pick_test_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr stage_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr stage_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr nav_test_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr nav_test_pub_;
  rclcpp_action::Client<nav2_msgs::action::NavigateToPose>::SharedPtr nav2_client_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr virt_pub_;
  rclcpp::TimerBase::SharedPtr virt_timer_;
  // Foxglove 지도·물체·경로(12-08)
  bool publish_viz_{true};
  double wrist_view_hz_{5.0};
  std::vector<double> pano_far_pose_, pano_near_pose_;
  std::vector<double> look_pose_;
  double pano_min_depth_m_{0.20}, finger_mask_v0_{0.62}, finger_mask_u0_{0.15}, finger_mask_u1_{0.65};
  std::vector<std::pair<double, double>> floor_obs_;   // virt_mu_
  std::vector<std::pair<double, double>> last_plan_;   // virt_mu_
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr items_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr plan_pub_;
  rclcpp::TimerBase::SharedPtr viz_timer_;
  std::string nav_backend_{"astar"}, nav2_action_{"navigate_to_pose"}, cmd_vel_topic_{"/cmd_vel"}, scan_topic_{"/scan"};
  bool push_low_objects_{true}, publish_virtual_{false};
  double nav2_timeout_s_{120.0}, nav2_lk_tol_{0.15}, nav2_handoff_m_{3.0}, nav2_stall_s_{15.0};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pick_test_pub_;  // 관절 측정이 없을 때(dry_run 시험) 가정 자세
  double grip_q_{0};
  bool have_q_{false};
  std::string holding_;
  tf2_ros::Buffer tf_buf_;
  tf2_ros::TransformListener tf_lis_;
  std::mutex mu_, grid_mu_;
  Pose pose_;
  bool have_odom_{false};
  std::chrono::steady_clock::time_point odom_t_{};
  rclcpp::Clock::SharedPtr mclk_;                            // 미션 시계(mnow·msleep)

  bool odom_fresh()
  {
    std::lock_guard<std::mutex> l(mu_);
    return have_odom_ && mnow() - odom_t_ < 500ms;
  }
  sensor_msgs::msg::LaserScan::SharedPtr scan_;
  factrio_interfaces::msg::RgbdFrame::SharedPtr rgbd_;
  sensor_msgs::msg::CompressedImage::SharedPtr body_;
  sensor_msgs::msg::CameraInfo::SharedPtr binfo_;
  double rgbd_t_{0}, body_t_{0};
  std::vector<double> hit_t_;
  std::vector<double> free_t_;                                 // 라이다 광선이 지나간 칸(벽 너머 같은 못 본 곳은 A*가 지나가지 않는다)
  double free_memory_s_{600.0};
  std::vector<Item> items_;
  int item_seq_{0};
  std::map<int, std::pair<double, double>> bins_;
  std::map<int, std::pair<double, double>> bin_n_;   // 수거함 입구 방향(태그 법선) 누적 합(오도메트리)
  double bin_front_m_{0.40}, bin_lat_tol_m_{0.03};
  // 연속·RAG·bag
  int max_pick_attempts_{10}, rescan_after_{2}, continuous_max_cycles_{0}, patrol_n_{8}, test_fail_attempts_{0};
  std::string arm_mode_, rgb_source_, floor_frame_, bag_dir_, bag_storage_, bag_preset_, rag_dir_, instruction_;
  double vla_timeout_s_{120}, idle_wait_s_{10}, bag_image_hz_{3}, bag_min_free_gb_{1}, bag_max_s_{1800};
  std::vector<double> patrol_radii_;
  std::vector<std::string> bag_topics_;
  bool rgb_fallback_{true}, force_rgb_{false}, use_depth_pro2_{true}, record_bag_param_{false}, bag_raw_color_{false}, rag_ingest_{true};
  factrio_brain_mission::BagRecorder bag_;
  factrio_brain_mission::GraspRagStore rag_;
  std::atomic<bool> recording_{false};
  double wrist_pub_t_{0}, color_t_{0}, vla_status_t_{0};
  sensor_msgs::msg::Image::SharedPtr color_;
  sensor_msgs::msg::CameraInfo::SharedPtr cinfo_;
  std::string vla_status_;
  std::mutex inject_mu_;
  std::vector<Item> injected_;
  std::map<int, std::pair<double, double>> injected_bins_;
  std::map<int, int> test_fails_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cinfo_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr vla_status_sub_, inject_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_, vla_start_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr vla_stop_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr wrist_pub_;
  bool explored_{false};
  std::atomic<bool> busy_{false}, cancel_{false};
  std::thread worker_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::RgbdFrame>::SharedPtr rgbd_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr body_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr binfo_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instr_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_, grip_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr reply_pub_;
  rclcpp::Publisher<factrio_interfaces::msg::RunEvent>::SharedPtr event_pub_;
};

int main(int argc, char ** argv)
{
  // 잡히지 않은 예외로 끝날 때 호출 스택을 남긴다(진단용, -rdynamic으로 함수 이름이 보인다)
  std::set_terminate([]() {
      void * bt[64];
      const int n = backtrace(bt, 64);
      std::fprintf(stderr, "[brain_mission_node] terminate: backtrace (%d frames)\n", n);
      backtrace_symbols_fd(bt, n, 2);
      std::abort();
    });
  rclcpp::init(argc, argv);
  auto node = std::make_shared<BrainMission>();
  rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 3);
  ex.add_node(node);
  ex.spin();
  rclcpp::shutdown();
  return 0;
}
