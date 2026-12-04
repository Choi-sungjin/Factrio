// 두뇌 다리 노드(brain_bridge_node): PC의 로컬 두뇌 서버(Qwen2.5-1.5B 두뇌 v5, learning/brain/brain_server.py)와
// 분리수거 미션 노드(recycling_mission_node)를 잇는다. 미션 노드 파일은 고치지 않는다.
//
//   /brain/instruction (std_msgs/String)  사용자 한국어 명령
//     → 두뇌 POST /v1/intent → do = sort | answer | ask | stop
//       sort  : 미션 노드가 알아듣는 명령으로 바꿔 /recycling_mission/instruction에 보냄(종류가 둘이면 하나씩 차례로)
//       answer·ask : /brain/reply로 두뇌의 말만 냄(움직임 없음)
//       stop  : /recycling_mission/cancel
//   /mission/events (RunEvent)를 모아, 미션이 끝나면(MISSION_DONE 등) 두뇌 POST /v1/report → /brain/reply
//   /brain/decision (std_msgs/String): 두뇌 판단 JSON(기록용)
// 움직임 여부는 미션 노드의 dry_run 설정을 따른다.

#include <curl/curl.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>

#include "factrio_interfaces/msg/run_event.hpp"

using namespace std::chrono_literals;
using nlohmann::json;

namespace
{
size_t write_cb(char * ptr, size_t size, size_t nmemb, void * userdata)
{
  static_cast<std::string *>(userdata)->append(ptr, size * nmemb);
  return size * nmemb;
}

const std::set<std::string> kTerminal = {
  "MISSION_DONE", "IGNORED", "SENSOR_TIMEOUT", "ERROR", "DRY_RUN_DONE", "DRY_RUN_COMPLETE", "CANCELLED"};

std::string kind_ko(const std::string & k)
{
  if (k == "can") {return "캔";}
  if (k == "bottle") {return "페트병";}
  if (k == "carton") {return "종이팩";}
  return k;
}
}  // namespace

class BrainBridge : public rclcpp::Node
{
public:
  BrainBridge()
  : Node("brain_bridge_node")
  {
    url_ = declare_parameter<std::string>("brain_url", "");
    if (url_.empty()) {
      const char * v = std::getenv("FACTRIO_BRAIN_URL");
      url_ = (v && *v) ? v : "http://localhost:47620";
    }
    while (!url_.empty() && url_.back() == '/') {url_.pop_back();}
    timeout_s_ = declare_parameter<int>("timeout_s", 40);
    mission_timeout_s_ = declare_parameter<double>("mission_timeout_s", 1800.0);
    all_instruction_ = declare_parameter<std::string>("all_instruction", "자율주행 분리수거해줘");
    curl_global_init(CURL_GLOBAL_DEFAULT);

    reply_pub_ = create_publisher<std_msgs::msg::String>("/brain/reply", 10);
    decision_pub_ = create_publisher<std_msgs::msg::String>("/brain/decision", 10);
    instr_pub_ = create_publisher<std_msgs::msg::String>("/recycling_mission/instruction", 10);
    cancel_pub_ = create_publisher<std_msgs::msg::Empty>("/recycling_mission/cancel", 10);
    instr_sub_ = create_subscription<std_msgs::msg::String>(
      "/brain/instruction", 10, [this](std_msgs::msg::String::ConstSharedPtr m) {on_instruction(m->data);});
    event_sub_ = create_subscription<factrio_interfaces::msg::RunEvent>(
      "/mission/events", 50, [this](factrio_interfaces::msg::RunEvent::ConstSharedPtr e) {on_event(*e);});
    timer_ = create_wall_timer(1s, [this]() {check_timeout();});

    json health;
    if (call("GET", "/health", json(), health)) {
      RCLCPP_INFO(get_logger(), "brain server %s (%s) ready. send: ros2 topic pub --once /brain/instruction std_msgs/msg/String \"{data: '분리수거해줘'}\"",
        url_.c_str(), health.value("model", std::string()).c_str());
    } else {
      RCLCPP_WARN(get_logger(), "brain server not reachable yet: %s", url_.c_str());
    }
  }

  ~BrainBridge() override
  {
    for (auto & t : workers_) {
      if (t.joinable()) {t.join();}
    }
  }

private:
  bool call(const std::string & method, const std::string & path, const json & body, json & out)
  {
    CURL * curl = curl_easy_init();
    if (!curl) {return false;}
    std::string resp;
    const std::string payload = body.is_null() ? std::string() : body.dump();
    const std::string full = url_ + path;
    struct curl_slist * headers = curl_slist_append(nullptr, "Content-Type: application/json");
    curl_easy_setopt(curl, CURLOPT_URL, full.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    if (method == "POST") {
      curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
      curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    }
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, static_cast<long>(timeout_s_));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 5L);
    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    if (rc != CURLE_OK || status != 200) {
      RCLCPP_ERROR(get_logger(), "brain %s: %s HTTP %ld %s", full.c_str(), curl_easy_strerror(rc), status, resp.substr(0, 160).c_str());
      return false;
    }
    try {
      out = json::parse(resp);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "brain %s: bad json: %s", full.c_str(), e.what());
      return false;
    }
    return true;
  }

  void reply(const std::string & text)
  {
    if (text.empty()) {return;}
    std_msgs::msg::String m;
    m.data = text;
    reply_pub_->publish(m);
    RCLCPP_INFO(get_logger(), "[REPLY] %s", text.c_str());
  }

  void send_mission(const std::string & kind)
  {
    std_msgs::msg::String m;
    m.data = kind.empty() ? all_instruction_ : kind_ko(kind) + "만 분리수거해줘";
    {
      std::lock_guard<std::mutex> lock(mu_);
      running_ = true;
      target_ = kind;
      started_ = std::chrono::steady_clock::now();
    }
    instr_pub_->publish(m);
    RCLCPP_INFO(get_logger(), "[MISSION] -> /recycling_mission/instruction: %s", m.data.c_str());
  }

  void on_instruction(const std::string & text)
  {
    RCLCPP_INFO(get_logger(), "[USER] %s", text.c_str());
    workers_.emplace_back([this, text]() {
        json d;
        if (!call("POST", "/v1/intent", json{{"instruction", text}}, d)) {
          reply("두뇌 서버에 연결하지 못했어요(" + url_ + ").");
          return;
        }
        std_msgs::msg::String dm;
        dm.data = d.dump();
        decision_pub_->publish(dm);
        const std::string act = d.value("do", std::string("answer"));
        RCLCPP_INFO(get_logger(), "[BRAIN] do=%s filter=%s thought=%s (%.0f ms)", act.c_str(),
          d.value("target_filter", std::string("all")).c_str(), d.value("thought", std::string()).c_str(),
          d.value("latency_ms", 0.0));
        if (act == "stop") {
          cancel_pub_->publish(std_msgs::msg::Empty());
          std::lock_guard<std::mutex> lock(mu_);
          queue_.clear();
          reply(d.value("say", std::string("멈출게요.")));
          return;
        }
        if (act != "sort") {
          reply(d.value("say", std::string()));
          return;
        }
        std::vector<std::string> kinds;
        for (const auto & k : d.value("kinds", json::array())) {kinds.push_back(k.get<std::string>());}
        {
          std::lock_guard<std::mutex> lock(mu_);
          if (running_) {
            reply("지금 하던 분리수거가 끝난 뒤에 다시 말씀해 주세요.");
            return;
          }
          instruction_ = text;
          kinds_ = kinds;
          events_ = json::array();
          queue_.clear();
          if (kinds.size() >= 2 && kinds.size() < 3) {
            for (const auto & k : kinds) {queue_.push_back(k);}
          } else {
            queue_.push_back(kinds.size() == 1 ? kinds[0] : std::string());
          }
        }
        next_or_report();
      });
  }

  void next_or_report()
  {
    std::string next;
    bool have_next = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!queue_.empty()) {
        next = queue_.front();
        queue_.pop_front();
        have_next = true;
      } else {
        running_ = false;
      }
    }
    if (have_next) {
      send_mission(next);
      return;
    }
    json body;
    {
      std::lock_guard<std::mutex> lock(mu_);
      body = json{{"instruction", instruction_}, {"kinds", kinds_}, {"events", events_}};
    }
    json r;
    if (call("POST", "/v1/report", body, r)) {
      reply(r.value("say", std::string()));
    }
  }

  void on_event(const factrio_interfaces::msg::RunEvent & e)
  {
    bool terminal = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!running_) {return;}
      events_.push_back(json{{"state", e.state}, {"reason", e.reason}, {"target", target_}});
      terminal = kTerminal.count(e.state) > 0;
    }
    if (terminal) {
      RCLCPP_INFO(get_logger(), "[MISSION] end: %s %s", e.state.c_str(), e.reason.c_str());
      workers_.emplace_back([this]() {next_or_report();});
    }
  }

  void check_timeout()
  {
    bool expired = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (running_ && std::chrono::steady_clock::now() - started_ > std::chrono::duration<double>(mission_timeout_s_)) {
        events_.push_back(json{{"state", "ERROR"}, {"reason", "bridge timeout waiting for mission end"}});
        queue_.clear();
        expired = true;
      }
    }
    if (expired) {
      workers_.emplace_back([this]() {next_or_report();});
    }
  }

  std::string url_;
  int timeout_s_{40};
  double mission_timeout_s_{1800.0};
  std::string all_instruction_;
  std::mutex mu_;
  bool running_{false};
  std::chrono::steady_clock::time_point started_;
  std::string instruction_;
  std::string target_;                 // 지금 미션 노드에 시킨 종류(전부면 빈 문자열)
  std::vector<std::string> kinds_;
  std::deque<std::string> queue_;
  json events_ = json::array();
  std::vector<std::thread> workers_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr reply_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr decision_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr instr_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr cancel_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instr_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::RunEvent>::SharedPtr event_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<BrainBridge>());
  rclcpp::shutdown();
  return 0;
}
