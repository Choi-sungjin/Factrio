#include "factrio_policy/openai_ws.hpp"

#include <sys/socket.h>
#include <sys/time.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl/host_name_verification.hpp>
#include <boost/asio/ssl/stream.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/ssl.hpp>
#include <boost/beast/websocket.hpp>
#include <boost/beast/websocket/ssl.hpp>
#include <nlohmann/json.hpp>

namespace beast = boost::beast;
namespace websocket = beast::websocket;
namespace net = boost::asio;
namespace ssl = net::ssl;
using tcp = net::ip::tcp;

namespace factrio_policy
{

namespace
{
constexpr const char * kHost = "api.openai.com";
constexpr const char * kPath = "/v1/responses";
constexpr auto kMaxAge = std::chrono::minutes(55);  // server closes connections at 60 min
// A connection idle this long is renewed before the next request: an idle socket dropped on the way (NAT,
// server) swallowed the request and nothing ever came back (Isaac 2026-12-05/06: hung after 3-4 min idle).
constexpr auto kMaxIdle = std::chrono::seconds(60);
// No first event within this -> the connection is treated as dead (normally < 1 s)
constexpr double kFirstEventS = 10.0;

double since(std::chrono::steady_clock::time_point t)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

struct OpenAiWebSocket::Impl
{
  net::io_context ioc;
  ssl::context ctx{ssl::context::tls_client};
  std::unique_ptr<websocket::stream<beast::ssl_stream<tcp::socket>>> ws;
};

OpenAiWebSocket::OpenAiWebSocket(std::string api_key, long timeout_s)
: impl_(std::make_unique<Impl>()), api_key_(std::move(api_key)), timeout_s_(timeout_s)
{
  impl_->ctx.set_default_verify_paths();
  impl_->ctx.set_verify_mode(ssl::verify_peer);
}

OpenAiWebSocket::~OpenAiWebSocket() {close();}

void OpenAiWebSocket::close()
{
  if (!impl_->ws) {return;}
  beast::error_code ec;
  impl_->ws->close(websocket::close_code::normal, ec);  // best effort
  impl_->ws.reset();
}

double OpenAiWebSocket::ensure_connected()
{
  std::lock_guard<std::mutex> lock(mutex_);
  return connect_locked(false);
}

double OpenAiWebSocket::refresh_if_idle(double idle_s)
{
  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {return -1.0;}
  const bool open = impl_->ws && impl_->ws->is_open();
  if (open && since(connected_at_) < std::chrono::duration<double>(kMaxAge).count() - 60.0 &&
    since(last_used_) < idle_s)
  {
    return 0.0;
  }
  return connect_locked(true);
}

double OpenAiWebSocket::connect_locked(bool force)
{
  const auto now = std::chrono::steady_clock::now();
  if (!force && impl_->ws && impl_->ws->is_open() && now - connected_at_ < kMaxAge &&
    (last_used_.time_since_epoch().count() == 0 || now - last_used_ < kMaxIdle))
  {
    return 0.0;
  }
  close();
  const auto t0 = std::chrono::steady_clock::now();
  auto ws = std::make_unique<websocket::stream<beast::ssl_stream<tcp::socket>>>(impl_->ioc, impl_->ctx);

  tcp::resolver resolver(impl_->ioc);
  auto & sock = beast::get_lowest_layer(*ws);
  net::connect(sock, resolver.resolve(kHost, "443"));
  // blocking reads/writes must not hang forever
  timeval tv{timeout_s_, 0};
  setsockopt(sock.native_handle(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(sock.native_handle(), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  if (!SSL_set_tlsext_host_name(ws->next_layer().native_handle(), kHost)) {
    throw std::runtime_error("TLS SNI setup failed");
  }
  ws->next_layer().set_verify_callback(ssl::host_name_verification(kHost));
  ws->next_layer().handshake(ssl::stream_base::client);

  const std::string auth = "Bearer " + api_key_;
  ws->set_option(websocket::stream_base::decorator([auth](websocket::request_type & req) {
      req.set(beast::http::field::authorization, auth);
    }));
  ws->read_message_max(64 * 1024 * 1024);
  ws->handshake(kHost, kPath);
  ws->text(true);

  impl_->ws = std::move(ws);
  connected_at_ = std::chrono::steady_clock::now();
  last_used_ = connected_at_;
  return since(t0);
}

OpenAiWebSocket::Reply OpenAiWebSocket::request(const std::string & event)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (int attempt = 0; attempt < 2; ++attempt) {
    Reply r;
    bool first = true;
    try {
      r.connect_s = connect_locked(false);
      r.reused = (r.connect_s == 0.0);
      const auto t0 = std::chrono::steady_clock::now();
      // Watchdog: Asio's blocking read polls forever and ignores SO_RCVTIMEO, so shut the socket down on a missed
      // deadline (no first event in kFirstEventS, or no completion in timeout_s_); the read then fails and the
      // catch below closes the stream (and reconnects once for a reused connection that sent nothing back).
      const int fd = beast::get_lowest_layer(*impl_->ws).native_handle();
      std::atomic<bool> got_first{false};
      std::mutex wm;
      std::condition_variable wcv;
      bool done = false;
      std::thread watchdog([&, fd]() {
          std::unique_lock<std::mutex> lk(wm);
          const auto first_dl = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(std::min<double>(kFirstEventS, timeout_s_)));
          const auto total_dl = t0 + std::chrono::seconds(timeout_s_);
          while (!done) {
            const auto dl = got_first ? total_dl : first_dl;
            if (wcv.wait_until(lk, dl) == std::cv_status::timeout && !done &&
              std::chrono::steady_clock::now() >= (got_first ? total_dl : first_dl))
            {
              ::shutdown(fd, SHUT_RDWR);
              return;
            }
          }
        });
      struct Stop
      {
        std::mutex & m; std::condition_variable & cv; bool & d; std::thread & t;
        ~Stop()
        {
          {std::lock_guard<std::mutex> lk(m); d = true;}
          cv.notify_all();
          if (t.joinable()) {t.join();}
        }
      } stop{wm, wcv, done, watchdog};
      impl_->ws->write(net::buffer(event));
      r.sent_bytes = static_cast<long>(event.size());
      while (true) {
        beast::flat_buffer buf;
        impl_->ws->read(buf);
        if (first) {
          r.first_event_s = since(t0);
          first = false;
          got_first = true;
          wcv.notify_all();
        }
        r.received_bytes += static_cast<long>(buf.size());
        const std::string msg = beast::buffers_to_string(buf.data());
        const auto j = nlohmann::json::parse(msg, nullptr, false);
        if (j.is_discarded()) {continue;}
        const std::string type = j.value("type", "");
        if (type == "response.completed") {
          r.total_s = since(t0);
          r.completed_json = msg;
          last_used_ = std::chrono::steady_clock::now();
          return r;
        }
        if (type == "error" || type == "response.failed" || type == "response.incomplete") {
          throw std::runtime_error("Responses WebSocket " + type + ": " + msg.substr(0, 400));
        }
      }
    } catch (...) {
      close();  // reset dead/idle socket
      // If an idle reused WebSocket was closed by the server before sending any event, reconnect once transparently!
      if (attempt == 0 && r.reused && first) {
        continue;
      }
      throw;
    }
  }
  throw std::runtime_error("WebSocket request failed after reconnect");
}

}  // namespace factrio_policy
