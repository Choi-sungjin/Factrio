#include "factrio_policy/gemini_client.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <utility>

namespace factrio_policy
{

namespace
{

constexpr std::array<const char *, 8> kCoordKeys = {
  "target_u", "target_v", "axis_u1", "axis_v1", "axis_u2", "axis_v2", "item_u", "item_v"
};

bool is_coord_key(const std::string & k)
{
  for (const char * ck : kCoordKeys) {
    if (k == ck) {return true;}
  }
  return false;
}

size_t gemini_write_cb(char * ptr, size_t size, size_t nmemb, void * userdata)
{
  static_cast<std::string *>(userdata)->append(ptr, size * nmemb);
  return size * nmemb;
}

size_t gemini_header_cb(char * ptr, size_t size, size_t nmemb, void * userdata)
{
  const size_t len = size * nmemb;
  std::string line(ptr, len);
  const auto colon = line.find(':');
  if (colon != std::string::npos) {
    std::string key = line.substr(0, colon);
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {return std::tolower(c);});
    std::string value = line.substr(colon + 1);
    const auto first = value.find_first_not_of(" \t");
    if (first != std::string::npos) {
      value.erase(0, first);
      const auto last = value.find_last_not_of(" \t\r\n");
      if (last != std::string::npos) {
        value.erase(last + 1);
      }
    } else {
      value.clear();
    }
    auto * timing = static_cast<ChatTiming *>(userdata);
    if (key == "x-goog-request-id" || (key == "x-request-id" && timing->request_id.empty())) {
      timing->request_id = value;
    }
  }
  return len;
}

std::string to_lower_copy(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {return std::tolower(c);});
  return s;
}

std::string to_upper_copy(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {return std::toupper(c);});
  return s;
}

// Strip OpenAI-only "additionalProperties" recursively and convert 0..1 image coordinate fields
// to Gemini Robotics ER native 0..1000 integer scale (-1 when unused/not visible).
nlohmann::json adapt_schema_for_gemini(const nlohmann::json & src, bool & adapted_coords)
{
  if (!src.is_object()) {
    return src;
  }
  nlohmann::json out = nlohmann::json::object();
  for (auto it = src.begin(); it != src.end(); ++it) {
    if (it.key() == "additionalProperties") {
      continue;
    }
    if (it.key() == "properties" && it.value().is_object()) {
      nlohmann::json props = nlohmann::json::object();
      for (auto pit = it.value().begin(); pit != it.value().end(); ++pit) {
        if (is_coord_key(pit.key()) && pit.value().is_object()) {
          adapted_coords = true;
          nlohmann::json prop = adapt_schema_for_gemini(pit.value(), adapted_coords);
          prop["type"] = "integer";
          prop["minimum"] = -1;
          prop["maximum"] = 1000;
          std::string desc = prop.value("description", "");
          desc += " [0..1000 integer scale: 0=left/top, 1000=right/bottom; -1 if unused/not visible]";
          prop["description"] = desc;
          props[pit.key()] = std::move(prop);
        } else {
          props[pit.key()] = adapt_schema_for_gemini(pit.value(), adapted_coords);
        }
      }
      out["properties"] = std::move(props);
    } else if (it.value().is_object()) {
      out[it.key()] = adapt_schema_for_gemini(it.value(), adapted_coords);
    } else if (it.value().is_array()) {
      nlohmann::json arr = nlohmann::json::array();
      for (const auto & el : it.value()) {
        arr.push_back(el.is_object() ? adapt_schema_for_gemini(el, adapted_coords) : el);
      }
      out[it.key()] = std::move(arr);
    } else {
      out[it.key()] = it.value();
    }
  }
  return out;
}

std::string adapt_system_prompt_for_gemini(
  const std::string & system_prompt, const nlohmann::json & schema, bool adapted_coords)
{
  std::string out = system_prompt;
  const bool has_props = schema.contains("properties") && schema["properties"].is_object();
  const auto & props = has_props ? schema["properties"] : nlohmann::json::object();

  if (adapted_coords) {
    out += "\n\n[GEMINI COORDINATE SCALE OVERRIDE — MANDATORY]\n"
      "All image coordinate fields (`target_u`, `target_v`, `axis_u1`, `axis_v1`, `axis_u2`, `axis_v2`, "
      "`item_u`, `item_v`) MUST be output as INTEGERS on a 0..1000 scale "
      "(u: 0 = left edge .. 1000 = right edge; v: 0 = top edge .. 1000 = bottom edge; -1 when unused or not visible). "
      "Do NOT output 0..1 decimals; for lying items, space (axis_u1, axis_v1) and (axis_u2, axis_v2) at least 150 apart on the 0..1000 scale.";
  }
  if (has_props && props.contains("posture")) {
    out += "\n\n[WRIST CAMERA TILT GEOMETRY NOTE]\n"
      "When mounted on the wrist in `look` pose, the RGB-D camera pitches DOWNWARD ~48 degrees toward the grey carpet floor. "
      "An object (bottle, can, or paper carton) lying horizontally on the floor pointing away from the robot appears elongated "
      "bottom-to-top in the 2D image with its side wall/label and cap/base visible -> classify that as `posture=\"lying\"` and "
      "provide `(axis_u1, axis_v1)` and `(axis_u2, axis_v2)` along its visible body centerline. Classify `posture=\"upright\"` "
      "ONLY when the object is standing vertically on its base so you look down onto its top cap/rim/face.";
  }
  if (has_props && props.contains("status") && !props.contains("action")) {
    out += "\n\n[WRIST GRIPPER OCCLUSION NOTE]\n"
      "In this close-up wrist view, the black LEFT finger sits near bottom-center while the RIGHT finger is toward bottom-right "
      "and is frequently hidden behind a held object! When a paper carton, can, or PET bottle fills the right half of the image "
      "pressed right up against the right edge of the bottom-center black finger, it IS pinched between the two fingers (`status=\"held\"`).";
  }
  return out;
}

// Convert 0..1000 integer coordinates back to 0.0..1.0 normalized doubles for downstream C++ & bag recalc.
std::string normalize_gemini_json_coords(const std::string & raw_json_text, bool adapted_coords)
{
  auto j = nlohmann::json::parse(raw_json_text);
  if (!adapted_coords || !j.is_object()) {
    return j.dump();
  }
  for (const char * ck : kCoordKeys) {
    auto it = j.find(ck);
    if (it != j.end() && it->is_number()) {
      const double v = it->get<double>();
      if (v < 0.0) {
        *it = -1.0;
      } else {
        *it = std::clamp(v / 1000.0, 0.0, 1.0);
      }
    }
  }
  return j.dump();
}

// Returns retry delay in seconds for transient per-minute rate limits, or < 0.0 when a daily/billing
// quota is exhausted (where sleeping 60s cannot recover).
double parse_retry_delay_s(const std::string & err_body)
{
  if (err_body.find("PerDay") != std::string::npos) {
    return -1.0;
  }
  try {
    const auto j = nlohmann::json::parse(err_body);
    if (j.contains("error") && j["error"].is_object() &&
      j["error"].contains("details") && j["error"]["details"].is_array())
    {
      for (const auto & d : j["error"]["details"]) {
        if (d.is_object() && d.contains("retryDelay") && d["retryDelay"].is_string()) {
          const std::string s = d["retryDelay"].get<std::string>();
          const double val = std::stod(s);
          if (std::isfinite(val) && val > 0.0) {
            return (val > 65.0) ? -1.0 : (val + 1.0);
          }
        }
      }
    }
  } catch (...) {
  }
  return 13.0;
}

std::string extract_interactions_text(const nlohmann::json & resp, ChatTiming & timing)
{
  if (resp.contains("id") && resp["id"].is_string() && timing.request_id.empty()) {
    timing.request_id = resp["id"].get<std::string>();
  }
  if (resp.contains("service_tier") && resp["service_tier"].is_string()) {
    timing.service_tier = resp["service_tier"].get<std::string>();
  }
  if (resp.contains("usage") && resp["usage"].is_object()) {
    const auto & u = resp["usage"];
    timing.prompt_tokens = u.value("total_input_tokens", 0);
    timing.completion_tokens =
      u.value("total_output_tokens", 0) + u.value("total_thought_tokens", 0);
  }
  if (resp.contains("steps") && resp["steps"].is_array()) {
    std::string text;
    for (const auto & step : resp["steps"]) {
      if (!step.is_object() || step.value("type", "") != "model_output") {continue;}
      if (!step.contains("content") || !step["content"].is_array()) {continue;}
      for (const auto & c : step["content"]) {
        if (c.is_object() && c.value("type", "") == "text" && c.contains("text") && c["text"].is_string()) {
          text += c["text"].get<std::string>();
        }
      }
    }
    if (!text.empty()) {return text;}
  }
  if (resp.contains("outputs") && resp["outputs"].is_array()) {
    std::string text;
    for (const auto & o : resp["outputs"]) {
      if (o.is_object() && o.value("type", "") == "text" && o.contains("text") && o["text"].is_string()) {
        text += o["text"].get<std::string>();
      }
    }
    if (!text.empty()) {return text;}
  }
  throw std::runtime_error("no model_output text in Gemini Interactions response");
}

std::string extract_generate_content_text(const nlohmann::json & resp, ChatTiming & timing)
{
  if (resp.contains("usageMetadata") && resp["usageMetadata"].is_object()) {
    const auto & u = resp["usageMetadata"];
    timing.prompt_tokens = u.value("promptTokenCount", 0);
    timing.completion_tokens = u.value("candidatesTokenCount", 0) + u.value("thoughtsTokenCount", 0);
  }
  if (resp.contains("candidates") && resp["candidates"].is_array() && !resp["candidates"].empty()) {
    const auto & cand = resp["candidates"][0];
    if (cand.contains("content") && cand["content"].is_object() &&
      cand["content"].contains("parts") && cand["content"]["parts"].is_array())
    {
      std::string text;
      for (const auto & p : cand["content"]["parts"]) {
        if (p.is_object() && !p.value("thought", false) && p.contains("text") && p["text"].is_string()) {
          text += p["text"].get<std::string>();
        }
      }
      if (!text.empty()) {return text;}
    }
  }
  throw std::runtime_error("no candidate text in Gemini generateContent response");
}

}  // namespace

GeminiClient::GeminiClient(
  std::string api_key,
  std::string model,
  long timeout_s,
  std::string endpoint,
  std::string action_thinking_level,
  std::string check_thinking_level,
  int max_429_retries)
: api_key_(std::move(api_key)),
  model_(std::move(model)),
  timeout_s_(timeout_s),
  endpoint_(to_lower_copy(std::move(endpoint))),
  action_thinking_level_(to_lower_copy(std::move(action_thinking_level))),
  check_thinking_level_(to_lower_copy(std::move(check_thinking_level))),
  max_429_retries_(std::max(0, max_429_retries))
{
  curl_global_init(CURL_GLOBAL_DEFAULT);
  if (endpoint_ != "interactions" && endpoint_ != "generate_content") {
    throw std::runtime_error("GeminiClient endpoint must be 'interactions' or 'generate_content': " + endpoint_);
  }
  curl_handle_ = curl_easy_init();
  if (!curl_handle_) {
    throw std::runtime_error("GeminiClient: curl_easy_init failed");
  }
}

GeminiClient::~GeminiClient()
{
  std::lock_guard<std::mutex> lk(curl_mutex_);
  if (curl_handle_) {
    curl_easy_cleanup(static_cast<CURL *>(curl_handle_));
    curl_handle_ = nullptr;
  }
}

ChatResult GeminiClient::chat_with_image(
  const std::string & system_prompt, const std::string & user_text,
  const std::string & jpeg_bytes, const nlohmann::json & schema) const
{
  ChatResult result;
  ChatTiming & timing = result.timing;
  const auto t_build = std::chrono::steady_clock::now();

  const bool is_action_schema =
    schema.contains("properties") && schema["properties"].is_object() &&
    schema["properties"].contains("action");
  const std::string & tlevel = is_action_schema ? action_thinking_level_ : check_thinking_level_;

  bool adapted_coords = false;
  const nlohmann::json gemini_schema = adapt_schema_for_gemini(schema, adapted_coords);
  const std::string gemini_sys = adapt_system_prompt_for_gemini(system_prompt, schema, adapted_coords);
  const std::string b64 = base64_encode(jpeg_bytes);

  const bool use_interactions = (endpoint_ == "interactions");
  const std::string url = use_interactions ?
    std::string("https://generativelanguage.googleapis.com/v1beta/interactions") :
    ("https://generativelanguage.googleapis.com/v1beta/models/" + model_ + ":generateContent");

  nlohmann::json body;
  if (use_interactions) {
    body = nlohmann::json{
      {"model", model_},
      {"store", false},
      {"system_instruction", gemini_sys},
      {"input", nlohmann::json::array({
          {{"type", "image"}, {"data", b64}, {"mime_type", "image/jpeg"}},
          {{"type", "text"}, {"text", user_text}}
        })},
      {"response_format", gemini_schema},
      {"generation_config", {{"thinking_level", tlevel}}}
    };
  } else {
    body = nlohmann::json{
      {"systemInstruction", {{"parts", nlohmann::json::array({{{"text", gemini_sys}}})}}},
      {"contents", nlohmann::json::array({
          {{"role", "user"}, {"parts", nlohmann::json::array({
                {{"inlineData", {{"mimeType", "image/jpeg"}, {"data", b64}}}},
                {{"text", user_text}}
              })}}
        })},
      {"generationConfig", {
          {"responseMimeType", "application/json"},
          {"responseJsonSchema", gemini_schema},
          {"thinkingConfig", {{"thinkingLevel", to_upper_copy(tlevel)}}}
        }}
    };
  }

  const std::string payload = body.dump();
  timing.build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build).count();
  timing.transport = use_interactions ? "https_interactions" : "https_generate_content";
  timing.service_tier = "thinking=" + tlevel;

  std::lock_guard<std::mutex> lk(curl_mutex_);
  CURL * curl = static_cast<CURL *>(curl_handle_);
  if (!curl) {
    throw std::runtime_error("GeminiClient: CURL handle closed");
  }

  std::string response;
  long status = 0;
  CURLcode res = CURLE_OK;

  for (int attempt = 0; attempt <= max_429_retries_; ++attempt) {
    response.clear();
    curl_easy_reset(curl);

    struct curl_slist * headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, ("x-goog-api-key: " + api_key_).c_str());

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, gemini_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, gemini_header_cb);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &timing);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_s_);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);

    res = curl_easy_perform(curl);
    status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);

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
    timing.reused_connection = (connect == 0.0 && tls == 0.0);
    timing.ttfb_s = ttfb;
    timing.total_s = total;
    timing.server_s = std::max(0.0, ttfb - tls);
    timing.network_s = std::max(0.0, total - timing.server_s);
    timing.upload_bytes = static_cast<long>(up);
    timing.download_bytes = static_cast<long>(down);

    curl_slist_free_all(headers);

    if (res == CURLE_OK && status == 429 && attempt < max_429_retries_) {
      const double wait_s = parse_retry_delay_s(response);
      if (wait_s > 0.0) {
        std::fprintf(
          stderr,
          "[GeminiClient] HTTP 429 per-minute rate-limit hit -> sleeping %.1f s before retry (%d/%d)\n",
          wait_s, attempt + 1, max_429_retries_);
        std::this_thread::sleep_for(std::chrono::duration<double>(wait_s));
        continue;
      }
    }
    break;
  }

  if (res != CURLE_OK) {
    throw std::runtime_error(std::string("Gemini HTTP request failed: ") + curl_easy_strerror(res));
  }
  if (status != 200) {
    throw std::runtime_error(
            "Gemini API HTTP " + std::to_string(status) + ": " + response.substr(0, 600));
  }

  const auto resp_json = nlohmann::json::parse(response);
  const std::string raw_model_json = use_interactions ?
    extract_interactions_text(resp_json, timing) :
    extract_generate_content_text(resp_json, timing);

  result.content = normalize_gemini_json_coords(raw_model_json, adapted_coords);
  return result;
}

}  // namespace factrio_policy
