#pragma once

#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace factrio_policy
{

class OpenAiWebSocket;

std::string base64_encode(const std::string & bytes);

// Timing of one API call. All values in seconds unless noted.
struct ChatTiming
{
  double build_s{0.0};        // base64 + JSON serialization (local)
  double dns_s{0.0};          // name lookup
  double connect_s{0.0};      // TCP connect
  double tls_s{0.0};          // TLS handshake
  double ttfb_s{0.0};         // request start -> first response byte
  double total_s{0.0};        // request start -> response fully received
  double server_s{-1.0};      // openai-processing-ms header (model inference on server), -1 if absent
  double network_s{0.0};      // total_s - server_s (transfer + queueing + handshakes)
  long upload_bytes{0};
  long download_bytes{0};
  int prompt_tokens{0};
  int completion_tokens{0};
  std::string request_id;     // x-request-id header
  std::string service_tier;   // tier reported by the API (Responses API)
  std::string transport;      // "http" or "websocket"
  bool reused_connection{false};  // websocket: no handshake in this call
};

struct ChatResult
{
  std::string content;
  ChatTiming timing;
};

// Minimal OpenAI client (libcurl): Chat Completions, or the Responses API when a service tier is set.
class OpenAiClient
{
public:
  // transport "http":      service_tier empty -> Chat Completions, set -> Responses API (HTTP)
  // transport "websocket": Responses API over a persistent WebSocket (service_tier optional)
  OpenAiClient(
    std::string api_key, std::string model, long timeout_s, std::string service_tier = "",
    std::string transport = "http");
  ~OpenAiClient();

  // Open the WebSocket now so the first request does not pay for the handshake. Returns seconds.
  double warmup();
  // WebSocket only: reconnect in the background after idle_s without a request (see OpenAiWebSocket::refresh_if_idle)
  double keep_warm(double idle_s);

  // Sends system prompt + user text + one JPEG image and asks for JSON that
  // follows `schema` (structured outputs).
  // Throws std::runtime_error on HTTP / API errors.
  ChatResult chat_with_image(
    const std::string & system_prompt, const std::string & user_text,
    const std::string & jpeg_bytes, const nlohmann::json & schema) const;

  const std::string & model() const {return model_;}
  const std::string & service_tier() const {return service_tier_;}
  const std::string & transport() const {return transport_;}

private:
  std::string api_key_;
  std::string model_;
  long timeout_s_;
  std::string service_tier_;
  std::string transport_;
  mutable std::unique_ptr<OpenAiWebSocket> ws_;
};

}  // namespace factrio_policy
