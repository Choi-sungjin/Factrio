// VLM 플래너 노드(PA18). VLA(vla_policy_node)와 따로 운용한다.
// 카메라 영상과 지시 문장을 맥북의 VLM 게이트웨이(learning/smolvla/vlm_server.py, 8771)로 보내
// "다음에 VLA가 할 서브태스크"를 받는다. 게이트웨이는 Mac의 Gemma 4을 중계한다.
//
// 기본은 관찰 전용이다(dispatch:=false). 이때는 /vla/start 발행자를 만들지도 않아서 팔이 움직일 수 없다.
// dispatch:=true일 때만 판정 함수(vlm_decide.hpp)를 통과한 서브태스크를 /vla/start로 보낸다.
//
// 흐름(dispatch:=true)
//   VLA가 쉬고 있을 때만 VLM에 묻는다 → 서브태스크 판정 → /vla/start → /vla/status가 끝나길 기다림 → 반복.
//   done을 연속으로 확인하면 끝낸다. 사람이 /vla/stop으로 멈췄거나(stopped) VLA 오류, 통신 오류 반복,
//   횟수 한도 초과면 멈추고 /vlm/resume을 기다린다(멈춘 팔을 플래너가 다시 움직이지 않게).
//
// 토픽
//   구독: 영상(image_topic), /vla/status(std_msgs/String, VLA 노드의 JSON),
//         /vlm/mission(String, 새 지시 — 이력·상태 초기화), /vlm/resume(Empty, 멈춤 해제)
//   발행: /vlm/decision(String, JSON: 서버 답 + 판정 act/why + 이력), /vlm/raw(String, 모델 원문),
//         /vla/start(String, dispatch:=true일 때만)
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>

#include "factrio_vla/http_client.hpp"
#include "factrio_vla/vlm_decide.hpp"

namespace
{

using namespace std::chrono_literals;
using Steady = std::chrono::steady_clock;
using json = nlohmann::json;
using factrio_vla::Act;

std::atomic<bool> g_signal{false};
void on_signal(int) {g_signal = true;}

class Stopping : public std::runtime_error
{
public:
  Stopping() : std::runtime_error("종료 중") {}
};

// /vla/status의 phase 분류. standby는 접기 "시작" 때 나오고 done은 접은 "뒤"에 나오므로 standby는 실행 중이다.
bool busy_phase(const std::string & p) {return p == "prepare" || p == "transit" || p == "act" || p == "standby";}
bool abnormal_phase(const std::string & p) {return p == "stopped" || p == "error";}

}  // namespace

class VlmPlannerNode : public rclcpp::Node
{
public:
  VlmPlannerNode()
  : Node("vlm_planner_node")
  {
    host_ = declare_parameter<std::string>("server_host", "127.0.0.1");
    port_ = static_cast<int>(declare_parameter<int64_t>("server_port", 8771));
    timeout_s_ = declare_parameter<double>("server_timeout_s", 90.0);
    mission_ = declare_parameter<std::string>("mission", "분리수거해줘");
    subtasks_ = declare_parameter<std::vector<std::string>>("subtasks", std::vector<std::string>{});
    const auto image_topic = declare_parameter<std::string>("image_topic", "/pa18/wrist/compressed");
    period_s_ = declare_parameter<double>("period_s", 3.0);
    dispatch_ = declare_parameter<bool>("dispatch", false);
    limits_.done_confirmations = static_cast<int>(declare_parameter<int64_t>("done_confirmations", 2));
    limits_.max_dispatch = static_cast<int>(declare_parameter<int64_t>("max_dispatch", 4));
    limits_.max_same_repeat = static_cast<int>(declare_parameter<int64_t>("max_same_repeat", 2));
    max_errors_ = static_cast<int>(declare_parameter<int64_t>("max_errors", 3));
    start_timeout_s_ = declare_parameter<double>("start_timeout_s", 10.0);
    image_width_ = static_cast<int>(declare_parameter<int64_t>("image_width", 512));
    jpeg_quality_ = static_cast<int>(declare_parameter<int64_t>("jpeg_quality", 85));
    if (mission_.empty()) {throw std::invalid_argument("mission이 비어 있어");}
    if (limits_.done_confirmations < 1 || limits_.max_dispatch < 1 || limits_.max_same_repeat < 1 ||
      max_errors_ < 1 || period_s_ < 0.0 || image_width_ < 64)
    {
      throw std::invalid_argument("done_confirmations·max_dispatch·max_same_repeat·max_errors는 1 이상, period_s는 0 이상");
    }

    image_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      image_topic, rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr m) {
        std::lock_guard<std::mutex> g(mu_);
        image_ = m;
        image_t_ = Steady::now();
      });
    status_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/status", 10, [this](std_msgs::msg::String::ConstSharedPtr m) {on_status(m->data);});
    mission_sub_ = create_subscription<std_msgs::msg::String>(
      "/vlm/mission", 10, [this](std_msgs::msg::String::ConstSharedPtr m) {on_mission(m->data);});
    resume_sub_ = create_subscription<std_msgs::msg::Empty>(
      "/vlm/resume", 10, [this](std_msgs::msg::Empty::ConstSharedPtr) {on_resume();});
    decision_pub_ = create_publisher<std_msgs::msg::String>("/vlm/decision", 10);
    raw_pub_ = create_publisher<std_msgs::msg::String>("/vlm/raw", 10);
    stop_sub_ = create_subscription<std_msgs::msg::Empty>(
      "/vla/stop", 10, [this](std_msgs::msg::Empty::ConstSharedPtr) {
        std::lock_guard<std::mutex> g(mu_);
        ++generation_;
        halted_ = true;
      });
    if (dispatch_) {start_pub_ = create_publisher<std_msgs::msg::String>("/vla/start", 10);}

    RCLCPP_INFO(
      get_logger(), "VLM 플래너 준비: 게이트웨이 http://%s:%d, 지시 \"%s\", %s", host_.c_str(), port_,
      mission_.c_str(), dispatch_ ? "dispatch:=true (VLA를 시작시킬 수 있음)" : "관찰 전용(dispatch:=false, 팔은 움직이지 않음)");
    worker_ = std::thread([this] {run();});
  }

  void shutdown()
  {
    stop_ = true;
    if (worker_.joinable()) {worker_.join();}
  }

private:
  void on_status(const std::string & data)
  {
    std::string phase;
    try {
      phase = json::parse(data).value("phase", "");
    } catch (const std::exception &) {
      return;
    }
    std::lock_guard<std::mutex> g(mu_);
    if (busy_phase(phase)) {
      vla_busy_ = true;
      awaiting_start_ = false;
    } else if (abnormal_phase(phase)) {
      vla_busy_ = false;
      awaiting_start_ = false;
      if (inflight_ && !history_.empty()) {
        // 이력은 "끝낸" 서브태스크만 남긴다. 중단·오류로 끝난 것은 VLM이 다음 단계를 잘못 고르지 않게 뺀다.
        RCLCPP_WARN(get_logger(), "끝내지 못한 서브태스크 \"%s\"를 이력에서 뺀다.", history_.back().c_str());
        history_.pop_back();
      }
      inflight_ = false;
      if (dispatch_ && !halted_) {
        halted_ = true;
        RCLCPP_WARN(
          get_logger(), "VLA가 \"%s\"로 끝났어. 자동 재시작을 멈춘다(이어가려면 /vlm/resume).", phase.c_str());
      }
    } else if (phase == "done" || phase == "idle") {
      vla_busy_ = false;
      inflight_ = false;
    }
  }

  void on_mission(const std::string & text)
  {
    if (text.empty()) {return;}
    std::lock_guard<std::mutex> g(mu_);
    ++generation_;
    mission_ = text;
    history_.clear();
    state_ = factrio_vla::PlannerState{};
    halted_ = false;
    mission_done_ = false;
    inflight_ = false;
    errors_ = 0;
    RCLCPP_INFO(get_logger(), "새 지시: \"%s\" (이력·상태 초기화)", text.c_str());
  }

  void on_resume()
  {
    std::lock_guard<std::mutex> g(mu_);
    ++generation_;
    halted_ = false;
    errors_ = 0;
    state_.dispatched = 0;  // 이어가기: 횟수 한도·반복 한도는 새로 센다(이력은 유지)
    state_.same_repeat = 0;
    RCLCPP_INFO(get_logger(), "멈춤 해제: 이어서 판단한다.");
  }

  void run()
  {
    while (!stop_ && rclcpp::ok() && !g_signal) {
      if (ready()) {
        query();
        for (double w = 0; w < period_s_ && !stop_ && !g_signal; w += 0.1) {std::this_thread::sleep_for(100ms);}
      } else {
        std::this_thread::sleep_for(100ms);
      }
    }
  }

  // 지금 VLM에 물어도 되는지. 관찰 전용이면 VLA 상태와 무관하게 영상만 있으면 된다.
  bool ready()
  {
    std::lock_guard<std::mutex> g(mu_);
    const auto now = Steady::now();
    if (mission_.empty() || !image_ || now - image_t_ > 1s) {return false;}
    if (!dispatch_) {return true;}
    if (halted_ || mission_done_) {return false;}
    if (awaiting_start_ && std::chrono::duration<double>(now - dispatched_at_).count() > start_timeout_s_) {
      awaiting_start_ = false;
      halted_ = true;
      RCLCPP_ERROR(
        get_logger(), "/vla/start를 보냈는데 VLA가 %.0f초 안에 시작하지 않았어. 멈춘다(/vla/start 구독자와 VLA 노드 확인 후 /vlm/resume).",
        start_timeout_s_);
      return false;
    }
    return !vla_busy_ && !awaiting_start_;
  }

  std::string encode(const sensor_msgs::msg::CompressedImage::ConstSharedPtr & m) const
  {
    cv::Mat bgr = cv::imdecode(std::vector<uint8_t>(m->data.begin(), m->data.end()), cv::IMREAD_COLOR);
    if (bgr.empty()) {throw std::runtime_error("손목 영상 디코딩 실패");}
    if (bgr.cols > image_width_) {
      const double sc = static_cast<double>(image_width_) / bgr.cols;
      cv::Mat small;
      cv::resize(bgr, small, cv::Size(image_width_, static_cast<int>(std::lround(bgr.rows * sc))), 0, 0, cv::INTER_AREA);
      bgr = small;
    }
    std::vector<std::uint8_t> jpg;
    cv::imencode(".jpg", bgr, jpg, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_});
    return factrio_vla::base64_encode(jpg);
  }

  // 블로킹 HTTP를 떼어낸 스레드에서 돌리고, 종료 신호가 오면 기다리지 않고 빠져나온다.
  factrio_vla::HttpResponse post(const std::string & body)
  {
    auto prom = std::make_shared<std::promise<factrio_vla::HttpResponse>>();
    auto fut = prom->get_future();
    std::thread(
      [prom, host = host_, port = port_, body, timeout = timeout_s_] {
        try {
          prom->set_value(factrio_vla::http_request(host, port, "POST", "/v1/plan", body, timeout));
        } catch (...) {
          prom->set_exception(std::current_exception());
        }
      }).detach();
    while (fut.wait_for(100ms) != std::future_status::ready) {
      if (stop_ || g_signal || !rclcpp::ok()) {throw Stopping();}
    }
    return fut.get();
  }

  void on_error(const std::string & what)
  {
    std::lock_guard<std::mutex> g(mu_);
    ++errors_;
    RCLCPP_WARN(get_logger(), "VLM 호출 실패 %d/%d: %s", errors_, max_errors_, what.c_str());
    if (dispatch_ && errors_ >= max_errors_ && !halted_) {
      halted_ = true;
      RCLCPP_ERROR(get_logger(), "VLM 오류가 계속돼서 멈춘다(복구 후 /vlm/resume).");
    }
  }

  void query()
  {
    sensor_msgs::msg::CompressedImage::ConstSharedPtr img;
    std::string mission;
    uint64_t generation;
    std::vector<std::string> history;
    {
      std::lock_guard<std::mutex> g(mu_);
      img = image_;
      mission = mission_;
      generation = generation_;
      history = history_;
    }
    json res;
    try {
      json req = {{"image_jpeg_b64", encode(img)}, {"mission", mission}, {"history", history}};
      if (!subtasks_.empty()) {req["subtasks"] = subtasks_;}
      const auto resp = post(req.dump());
      if (resp.status == 429 || (resp.status == 503 &&
          json::parse(resp.body).value("state", "") == "warming")) {
        // Never queue a robot observation across a model reload. Next query takes a new frame.
        return;
      }
      if (resp.status != 200) {
        throw std::runtime_error("게이트웨이 HTTP " + std::to_string(resp.status) + ": " + resp.body.substr(0, 200));
      }
      res = json::parse(resp.body);
    } catch (const Stopping &) {
      return;
    } catch (const std::exception & e) {
      on_error(e.what());
      return;
    }
    handle(res, mission, generation);
  }

  void handle(const json & res, const std::string & asked_mission, uint64_t generation)
  {
    factrio_vla::VlmDecision d;
    try {
      d.subtask = res.at("subtask").get<std::string>();
      d.done = res.at("done").get<bool>();
      d.valid = res.value("valid", false);
    } catch (const std::exception & e) {
      on_error(std::string("게이트웨이 응답 형식 오류: ") + e.what());
      return;
    }
    factrio_vla::Verdict v;
    json history;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (generation != generation_ || asked_mission != mission_) {
        RCLCPP_INFO(get_logger(), "묻는 사이에 지시가 바뀌어서 이 판단은 버려.");
        return;
      }
      if (dispatch_ && (halted_ || vla_busy_ || awaiting_start_ || Steady::now()-image_t_ > 1s)) {
        return;
      }
      errors_ = 0;
      factrio_vla::PlannerState scratch = state_;  // 관찰 전용이면 상태를 바꾸지 않는다
      v = factrio_vla::decide(d, dispatch_ ? state_ : scratch, limits_);
      if (dispatch_) {
        if (v.act == Act::kDispatch) {
          history_.push_back(d.subtask);
          awaiting_start_ = true;
          inflight_ = true;
          dispatched_at_ = Steady::now();
        } else if (v.act == Act::kMissionDone) {
          mission_done_ = true;
        } else if (v.act == Act::kHalt) {
          halted_ = true;
        }
      }
      history = history_;
    }

    std_msgs::msg::String raw;
    raw.data = res.value("raw", std::string());
    raw_pub_->publish(raw);
    json out = res;
    out.erase("raw");
    // 관찰 전용이면 "보냈다"로 읽히지 않게 observe_ 를 붙인다(보낼 수 있었다면 이 판단이었다는 뜻).
    out["act"] = (dispatch_ ? std::string() : std::string("observe_")) + factrio_vla::act_name(v.act);
    out["why"] = v.why;
    out["dispatch_enabled"] = dispatch_;
    out["history"] = history;
    std_msgs::msg::String dm;
    dm.data = out.dump();
    decision_pub_->publish(dm);
    RCLCPP_INFO(
      get_logger(), "판단: 서브태스크=\"%s\" done=%s → %s (%s), VLM %.0f ms", d.subtask.c_str(), d.done ? "true" : "false",
      factrio_vla::act_name(v.act), v.why.c_str(), res.value("ms_infer", 0.0));

    if (dispatch_ && v.act == Act::kDispatch) {
      std_msgs::msg::String start;
      start.data = d.subtask;
      std::lock_guard<std::mutex> g(mu_);
      if (halted_ || stop_ || g_signal || generation != generation_) {return;}
      start_pub_->publish(start);
      RCLCPP_WARN(get_logger(), "/vla/start 발행: \"%s\"", d.subtask.c_str());
    } else if (dispatch_ && v.act == Act::kHalt) {
      RCLCPP_ERROR(get_logger(), "멈춤: %s (이어가려면 /vlm/resume)", v.why.c_str());
    } else if (dispatch_ && v.act == Act::kMissionDone) {
      RCLCPP_INFO(get_logger(), "지시 완료: \"%s\"", asked_mission.c_str());
    }
  }

  std::string host_, mission_;
  int port_ = 8771, image_width_ = 512, jpeg_quality_ = 85, max_errors_ = 3;
  double timeout_s_ = 90.0, period_s_ = 3.0, start_timeout_s_ = 10.0;
  bool dispatch_ = false;
  std::vector<std::string> subtasks_;
  factrio_vla::PlannerLimits limits_;

  std::mutex mu_;  // 아래 상태를 모두 보호한다(mission_ 포함)
  sensor_msgs::msg::CompressedImage::ConstSharedPtr image_;
  Steady::time_point image_t_, dispatched_at_;
  bool vla_busy_ = false, awaiting_start_ = false, halted_ = false, mission_done_ = false;
  bool inflight_ = false;  // 방금 보낸 서브태스크가 아직 끝나지 않음(done 전)
  uint64_t generation_ = 0;
  int errors_ = 0;
  std::vector<std::string> history_;
  factrio_vla::PlannerState state_;

  std::atomic<bool> stop_{false};
  std::thread worker_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr image_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_, mission_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr resume_sub_, stop_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr decision_pub_, raw_pub_, start_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  int rc = 0;
  try {
    auto node = std::make_shared<VlmPlannerNode>();
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    std::thread spin([&exec] {exec.spin();});
    while (!g_signal && rclcpp::ok()) {std::this_thread::sleep_for(50ms);}
    node->shutdown();
    exec.cancel();
    spin.join();
  } catch (const std::exception & e) {
    std::fprintf(stderr, "vlm_planner_node: %s\n", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
