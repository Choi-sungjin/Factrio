#pragma once

#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "factrio_policy/openai_client.hpp"

namespace factrio_policy
{

// Gemini Robotics Embodied Reasoning client (libcurl, persistent HTTPS/HTTP2 connection).
// Drop-in signature match for OpenAiClient::chat_with_image():
//   - Accepts Factrio's 0..1 normalized JSON schemas, strips OpenAI-only "additionalProperties",
//     adapts image coordinate fields (target_u/v, axis_u1..v2, item_u/v) to Gemini Robotics ER's
//     native 0..1000 integer scale (-1 when unused), and divides returned coordinates by 1000.0
//     so all downstream C++ geometry, /gpt_action/* topics, and bag recalculations remain identical.
//   - Uses `action_thinking_level` (default "medium") for object selection & axis pointing, and
//     `check_thinking_level` (default "minimal") for grasp_check / place_check.
class GeminiClient
{
public:
  GeminiClient(
    std::string api_key,
    std::string model = "gemini-robotics-er-2-preview",
    long timeout_s = 45,
    std::string endpoint = "generate_content",
    std::string action_thinking_level = "low",
    std::string check_thinking_level = "minimal",
    int max_429_retries = 3);
  ~GeminiClient();

  GeminiClient(const GeminiClient &) = delete;
  GeminiClient & operator=(const GeminiClient &) = delete;

  double warmup() {return 0.0;}
  double keep_warm(double) {return 0.0;}

  ChatResult chat_with_image(
    const std::string & system_prompt, const std::string & user_text,
    const std::string & jpeg_bytes, const nlohmann::json & schema) const;

  const std::string & model() const {return model_;}
  const std::string & endpoint() const {return endpoint_;}
  const std::string & action_thinking_level() const {return action_thinking_level_;}
  const std::string & check_thinking_level() const {return check_thinking_level_;}

private:
  std::string api_key_;
  std::string model_;
  long timeout_s_;
  std::string endpoint_;               // "interactions" (/v1beta/interactions) or "generate_content"
  std::string action_thinking_level_;  // "minimal" | "low" | "medium" | "high"
  std::string check_thinking_level_;   // "minimal" | "low" | "medium" | "high"
  int max_429_retries_;

  mutable std::mutex curl_mutex_;
  mutable void * curl_handle_{nullptr};
};

}  // namespace factrio_policy
