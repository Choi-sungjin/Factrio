#pragma once

#include <chrono>
#include <memory>
#include <mutex>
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
  // Background keep-warm: when no request has used the connection for idle_s (below the 60 s renew limit), reconnect
  // now so the next request reuses a fresh one. Never waits for a running request. Returns the handshake seconds,
  // 0 when nothing was needed, -1 when a request held the connection. Throws on connect errors.
  double refresh_if_idle(double idle_s);

private:
  void close();
  double connect_locked(bool force);
  std::mutex mutex_;   // one user of the stream at a time (pick / place requests and the grasp-check thread)

  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string api_key_;
  long timeout_s_;
  std::chrono::steady_clock::time_point connected_at_{};
  std::chrono::steady_clock::time_point last_used_{};   // last completed request: idle connections are renewed
};

}  // namespace factrio_policy
