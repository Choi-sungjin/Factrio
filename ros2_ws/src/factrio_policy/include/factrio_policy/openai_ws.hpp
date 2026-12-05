#pragma once

#include <chrono>
#include <memory>
#include <string>

namespace factrio_policy
{

// Persistent WebSocket connection to the OpenAI Responses API (wss://api.openai.com/v1/responses).
// One request at a time: send a `response.create` event, read events until the response finishes.
// Reconnects on error and before the 60-minute connection limit.
class OpenAiWebSocket
{
public:
  OpenAiWebSocket(std::string api_key, long timeout_s);
  ~OpenAiWebSocket();

  // Connect now (TLS + WebSocket handshake) unless already connected. Returns seconds spent.
  double ensure_connected();

  struct Reply
  {
    std::string completed_json;  // the `response.completed` event
    double connect_s{0.0};       // handshake time spent in this call (0 when reused)
    double first_event_s{0.0};   // send -> first server event
    double total_s{0.0};         // send -> response.completed
    long sent_bytes{0};
    long received_bytes{0};
    bool reused{false};
  };
  // `event` is the full response.create event (JSON text). Throws on error.
  Reply request(const std::string & event);

private:
  void close();

  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string api_key_;
  long timeout_s_;
  std::chrono::steady_clock::time_point connected_at_{};
  std::chrono::steady_clock::time_point last_used_{};   // last completed request: idle connections are renewed
};

}  // namespace factrio_policy
