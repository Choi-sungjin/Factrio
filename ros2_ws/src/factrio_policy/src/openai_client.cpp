#include "factrio_policy/openai_client.hpp"
#include "factrio_policy/openai_ws.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace factrio_policy
{

std::string base64_encode(const std::string & bytes)
{
  static const char * table =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2) / 3) * 4);
  size_t i = 0;
  while (i + 2 < bytes.size()) {
    const uint32_t n = (static_cast<uint8_t>(bytes[i]) << 16) |
      (static_cast<uint8_t>(bytes[i + 1]) << 8) | static_cast<uint8_t>(bytes[i + 2]);
    out += table[(n >> 18) & 63];
    out += table[(n >> 12) & 63];
    out += table[(n >> 6) & 63];
    out += table[n & 63];
    i += 3;
  }
  if (i + 1 == bytes.size()) {
    const uint32_t n = static_cast<uint8_t>(bytes[i]) << 16;
    out += table[(n >> 18) & 63];
    out += table[(n >> 12) & 63];
    out += "==";
  } else if (i + 2 == bytes.size()) {
    const uint32_t n = (static_cast<uint8_t>(bytes[i]) << 16) |
      (static_cast<uint8_t>(bytes[i + 1]) << 8);
    out += table[(n >> 18) & 63];
    out += table[(n >> 12) & 63];
    out += table[(n >> 6) & 63];
    out += '=';
  }
  return out;
}

namespace
{
size_t write_cb(char * ptr, size_t size, size_t nmemb, void * userdata)
{
  static_cast<std::string *>(userdata)->append(ptr, size * nmemb);
  return size * nmemb;
}

// Collects the response headers we care about (keys lower-cased).
size_t header_cb(char * ptr, size_t size, size_t nmemb, void * userdata)
{
  const size_t len = size * nmemb;
  std::string line(ptr, len);
  const auto colon = line.find(':');
  if (colon != std::string::npos) {
    std::string key = line.substr(0, colon);
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {return std::tolower(c);});
    std::string value = line.substr(colon + 1);
    value.erase(0, value.find_first_not_of(" \t"));
    value.erase(value.find_last_not_of(" \t\r\n") + 1);
    auto * timing = static_cast<ChatTiming *>(userdata);
    if (key == "openai-processing-ms") {
      try {
        timing->server_s = std::stod(value) / 1000.0;
      } catch (...) {
      }
    } else if (key == "x-request-id") {
      timing->request_id = value;
    }
  }
  return len;
}
}  // namespace

OpenAiClient::OpenAiClient(
  std::string api_key, std::string model, long timeout_s, std::string service_tier,
  std::string transport)
: api_key_(std::move(api_key)), model_(std::move(model)), timeout_s_(timeout_s),
  service_tier_(std::move(service_tier)), transport_(std::move(transport))
{
  curl_global_init(CURL_GLOBAL_DEFAULT);
  if (transport_ == "websocket") {
    ws_ = std::make_unique<OpenAiWebSocket>(api_key_, timeout_s_);
  } else if (transport_ != "http") {
    throw std::runtime_error("transport must be http or websocket: " + transport_);
  }
}

OpenAiClient::~OpenAiClient() = default;

double OpenAiClient::warmup()
{
  return ws_ ? ws_->ensure_connected() : 0.0;
}

double OpenAiClient::keep_warm(double idle_s)
{
  return ws_ ? ws_->refresh_if_idle(idle_s) : 0.0;
}

namespace
{
// Pull the structured-output text, usage and tier out of a Responses API response object.
ChatResult parse_responses(const nlohmann::json & resp, ChatResult & result, const std::string & raw)
{
  if (resp.contains("id") && resp["id"].is_string() && result.timing.request_id.empty()) {
    result.timing.request_id = resp["id"].get<std::string>();
  }
  if (resp.contains("usage") && resp["usage"].is_object()) {
    result.timing.prompt_tokens = resp["usage"].value("input_tokens", 0);
    result.timing.completion_tokens = resp["usage"].value("output_tokens", 0);
  }
  if (resp.contains("service_tier") && resp["service_tier"].is_string()) {
    result.timing.service_tier = resp["service_tier"].get<std::string>();
  }
  for (const auto & item : resp.at("output")) {
    if (item.value("type", "") != "message") {continue;}
    for (const auto & c : item.at("content")) {
      if (c.value("type", "") == "refusal") {
        throw std::runtime_error("model refusal: " + c.value("refusal", ""));
      }
      if (c.value("type", "") == "output_text") {
        result.content = c.at("text").get<std::string>();
        return result;
      }
    }
  }
  throw std::runtime_error("no output_text in Responses API reply: " + raw.substr(0, 300));
}
}  // namespace

ChatResult OpenAiClient::chat_with_image(
  const std::string & system_prompt, const std::string & user_text,
  const std::string & jpeg_bytes, const nlohmann::json & schema) const
{
  ChatResult result;
  ChatTiming & timing = result.timing;
  const auto t_build = std::chrono::steady_clock::now();
  const bool responses_api = !service_tier_.empty() || ws_;
  const std::string image_url = "data:image/jpeg;base64," + base64_encode(jpeg_bytes);
  nlohmann::json body = responses_api ?
    nlohmann::json{
    {"model", model_},
    {"input", nlohmann::json::array({
        {{"role", "system"}, {"content", nlohmann::json::array({
            {{"type", "input_text"}, {"text", system_prompt}}})}},
        {{"role", "user"}, {"content", nlohmann::json::array({
            {{"type", "input_text"}, {"text", user_text}},
            {{"type", "input_image"}, {"image_url", image_url}}})}}
      })},
    {"text", {{"format", {{"type", "json_schema"}, {"name", "robot_action"}, {"strict", true},
          {"schema", schema}}}}}
  } :
    nlohmann::json{
    {"model", model_},
    {"messages", nlohmann::json::array({
        {{"role", "system"}, {"content", system_prompt}},
        {{"role", "user"}, {"content", nlohmann::json::array({
            {{"type", "text"}, {"text", user_text}},
            {{"type", "image_url"}, {"image_url", {
                {"url", image_url}}}}
          })}}
      })},
    {"response_format", {
        {"type", "json_schema"},
        {"json_schema", {{"name", "robot_action"}, {"strict", true}, {"schema", schema}}}
      }}
  };
  if (responses_api && !service_tier_.empty()) {
    body["service_tier"] = service_tier_;
  }
  if (ws_) {
    // WebSocket: the event mirrors the Responses create body plus its type
    body["type"] = "response.create";
    const std::string event = body.dump();
    timing.build_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build).count();
    const auto reply = ws_->request(event);
    timing.transport = "websocket";
    timing.reused_connection = reply.reused;
    timing.connect_s = reply.connect_s;
    timing.ttfb_s = reply.first_event_s;
    timing.total_s = reply.total_s;
    timing.server_s = std::max(0.0, reply.total_s - reply.first_event_s);
    timing.network_s = reply.connect_s + reply.first_event_s;
    timing.upload_bytes = reply.sent_bytes;
    timing.download_bytes = reply.received_bytes;
    const auto done = nlohmann::json::parse(reply.completed_json);
    return parse_responses(done.at("response"), result, reply.completed_json);
  }
  timing.transport = "http";
  const std::string payload = body.dump();
  timing.build_s =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build).count();

  CURL * curl = curl_easy_init();
  if (!curl) {
    throw std::runtime_error("curl_easy_init failed");
  }
  std::string response;
  struct curl_slist * headers = nullptr;
  headers = curl_slist_append(headers, "Content-Type: application/json");
  headers = curl_slist_append(headers, ("Authorization: Bearer " + api_key_).c_str());

  curl_easy_setopt(
    curl, CURLOPT_URL, responses_api ? "https://api.openai.com/v1/responses" :
    "https://api.openai.com/v1/chat/completions");
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
  curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header_cb);
  curl_easy_setopt(curl, CURLOPT_HEADERDATA, &timing);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_s_);

  const CURLcode res = curl_easy_perform(curl);
  long status = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);

  // libcurl timings are cumulative from the start of the request.
  double dns = 0, connect = 0, tls = 0, ttfb = 0, total = 0;
  curl_off_t up = 0, down = 0;
  curl_easy_getinfo(curl, CURLINFO_NAMELOOKUP_TIME, &dns);
  curl_easy_getinfo(curl, CURLINFO_CONNECT_TIME, &connect);
  curl_easy_getinfo(curl, CURLINFO_APPCONNECT_TIME, &tls);
  curl_easy_getinfo(curl, CURLINFO_STARTTRANSFER_TIME, &ttfb);
  curl_easy_getinfo(curl, CURLINFO_TOTAL_TIME, &total);
  curl_easy_getinfo(curl, CURLINFO_SIZE_UPLOAD_T, &up);
  curl_easy_getinfo(curl, CURLINFO_SIZE_DOWNLOAD_T, &down);
  timing.dns_s = dns;
  timing.connect_s = std::max(0.0, connect - dns);
  timing.tls_s = std::max(0.0, tls - connect);
  timing.ttfb_s = ttfb;
  timing.total_s = total;
  timing.network_s = timing.server_s >= 0 ? std::max(0.0, total - timing.server_s) : -1.0;
  timing.upload_bytes = static_cast<long>(up);
  timing.download_bytes = static_cast<long>(down);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);

  if (res != CURLE_OK) {
    throw std::runtime_error(std::string("HTTP request failed: ") + curl_easy_strerror(res));
  }
  if (status != 200) {
    throw std::runtime_error("OpenAI API HTTP " + std::to_string(status) + ": " + response);
  }

  const auto json = nlohmann::json::parse(response);
  if (responses_api) {
    return parse_responses(json, result, response);
  }
  if (json.contains("usage")) {
    timing.prompt_tokens = json["usage"].value("prompt_tokens", 0);
    timing.completion_tokens = json["usage"].value("completion_tokens", 0);
  }
  const auto & message = json.at("choices").at(0).at("message");
  if (message.contains("refusal") && !message["refusal"].is_null()) {
    throw std::runtime_error("model refusal: " + message["refusal"].get<std::string>());
  }
  result.content = message.at("content").get<std::string>();
  return result;
}

}  // namespace factrio_policy
