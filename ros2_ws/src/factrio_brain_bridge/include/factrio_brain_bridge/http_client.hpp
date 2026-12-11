// PC 두뇌 서버(learning/brain/brain_server.py)용 최소 HTTP/1.1 클라이언트(헤더만).
// libcurl 없이 POSIX 소켓만 쓴다. factrio_vla/http_client와 같은 방식. 이 파일은 factrio_brain_mission에도 같은 내용으로 있다.
#pragma once

#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace factrio_http
{

struct Response
{
  int status = 0;
  std::string body;
};

struct Url
{
  std::string host;
  int port = 80;
  std::string prefix;  // "http://host:port/api" 의 "/api"
};

// "http://host[:port][/prefix]" 만 받는다(https 없음).
inline Url parse_url(const std::string & url)
{
  std::string s = url;
  const std::string scheme = "http://";
  if (s.rfind(scheme, 0) == 0) {s = s.substr(scheme.size());}
  Url u;
  const size_t slash = s.find('/');
  std::string hostport = slash == std::string::npos ? s : s.substr(0, slash);
  if (slash != std::string::npos) {u.prefix = s.substr(slash);}
  while (!u.prefix.empty() && u.prefix.back() == '/') {u.prefix.pop_back();}
  const size_t colon = hostport.rfind(':');
  if (colon != std::string::npos) {
    u.host = hostport.substr(0, colon);
    u.port = std::atoi(hostport.c_str() + colon + 1);
  } else {
    u.host = hostport;
  }
  if (u.host.empty() || u.port <= 0) {throw std::runtime_error("잘못된 서버 주소: " + url);}
  return u;
}

namespace detail
{
using Clock = std::chrono::steady_clock;

inline int remaining_ms(Clock::time_point deadline)
{
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
  if (ms <= 0) {throw std::runtime_error("서버 응답 시간 초과");}
  return static_cast<int>(ms);
}

inline void wait_fd(int fd, short events, Clock::time_point deadline)
{
  for (;;) {
    pollfd p{fd, events, 0};
    const int r = ::poll(&p, 1, remaining_ms(deadline));
    if (r > 0) {return;}
    if (r == 0) {throw std::runtime_error("서버 응답 시간 초과");}
    if (errno != EINTR) {throw std::runtime_error(std::string("poll 실패: ") + std::strerror(errno));}
  }
}

struct Fd
{
  int fd;
  explicit Fd(int f) : fd(f) {}
  ~Fd() {if (fd >= 0) {::close(fd);}}
  Fd(const Fd &) = delete;
  Fd & operator=(const Fd &) = delete;
};
}  // namespace detail

// 연결부터 응답 끝까지 timeout_s 안에 끝나야 한다. 실패하면 std::runtime_error.
inline Response request(
  const std::string & base_url, const std::string & method, const std::string & path, const std::string & body,
  double timeout_s, double connect_timeout_s = 5.0)
{
  using detail::Clock;
  const Url u = parse_url(base_url);
  const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000));
  const auto connect_deadline = std::min(
    deadline, Clock::now() + std::chrono::milliseconds(static_cast<int64_t>(connect_timeout_s * 1000)));
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo * res = nullptr;
  const int gai = ::getaddrinfo(u.host.c_str(), std::to_string(u.port).c_str(), &hints, &res);
  if (gai != 0) {throw std::runtime_error("서버 주소 해석 실패: " + u.host + " (" + gai_strerror(gai) + ")");}
  std::string last_error = "연결 실패";
  int sock = -1;
  for (addrinfo * a = res; a != nullptr && sock < 0; a = a->ai_next) {
    const int fd = ::socket(a->ai_family, a->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, a->ai_protocol);
    if (fd < 0) {continue;}
    if (::connect(fd, a->ai_addr, a->ai_addrlen) == 0 || errno == EINPROGRESS) {
      try {
        detail::wait_fd(fd, POLLOUT, connect_deadline);
        int err = 0;
        socklen_t len = sizeof(err);
        ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
        if (err == 0) {sock = fd; break;}
        last_error = std::strerror(err);
      } catch (const std::exception & e) {
        last_error = e.what();
      }
    } else {
      last_error = std::strerror(errno);
    }
    ::close(fd);
  }
  ::freeaddrinfo(res);
  if (sock < 0) {throw std::runtime_error("서버 " + u.host + ":" + std::to_string(u.port) + " 연결 실패: " + last_error);}
  detail::Fd guard(sock);

  std::string req = method + " " + u.prefix + path + " HTTP/1.1\r\nHost: " + u.host + ":" + std::to_string(u.port) +
    "\r\nConnection: close\r\nAccept: application/json\r\n";
  if (!body.empty() || method == "POST") {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n";
  req += body;
  for (size_t sent = 0; sent < req.size(); ) {
    detail::wait_fd(sock, POLLOUT, deadline);
    const ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) {continue;}
      throw std::runtime_error(std::string("요청 전송 실패: ") + std::strerror(errno));
    }
    sent += static_cast<size_t>(n);
  }

  std::string raw;
  char buf[16384];
  size_t want = std::string::npos;  // 머리 + Content-Length를 알면 거기까지만 읽는다
  for (;;) {
    if (want != std::string::npos && raw.size() >= want) {break;}
    detail::wait_fd(sock, POLLIN, deadline);
    const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
    if (n == 0) {break;}
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) {continue;}
      throw std::runtime_error(std::string("응답 수신 실패: ") + std::strerror(errno));
    }
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > (32u << 20)) {throw std::runtime_error("응답이 너무 큼");}
    if (want == std::string::npos) {
      const size_t he = raw.find("\r\n\r\n");
      if (he != std::string::npos) {
        std::string head = raw.substr(0, he);
        for (auto & c : head) {c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));}
        const size_t cl = head.find("content-length:");
        if (cl != std::string::npos) {want = he + 4 + std::strtoul(head.c_str() + cl + 15, nullptr, 10);}
      }
    }
  }
  const size_t head_end = raw.find("\r\n\r\n");
  if (raw.rfind("HTTP/", 0) != 0 || head_end == std::string::npos) {throw std::runtime_error("HTTP 응답 형식 오류");}
  Response out;
  out.status = std::atoi(raw.c_str() + raw.find(' ') + 1);
  out.body = raw.substr(head_end + 4);
  if (want != std::string::npos && out.body.size() > want - head_end - 4) {out.body.resize(want - head_end - 4);}
  return out;
}

inline std::string base64(const uint8_t * data, size_t size)
{
  static const char * t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((size + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < size; i += 3) {
    const uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | data[i + 2];
    out += t[v >> 18 & 63];
    out += t[v >> 12 & 63];
    out += t[v >> 6 & 63];
    out += t[v & 63];
  }
  if (i < size) {
    uint32_t v = uint32_t(data[i]) << 16;
    if (i + 1 < size) {v |= uint32_t(data[i + 1]) << 8;}
    out += t[v >> 18 & 63];
    out += t[v >> 12 & 63];
    out += i + 1 < size ? t[v >> 6 & 63] : '=';
    out += '=';
  }
  return out;
}

inline std::string base64(const std::vector<unsigned char> & v) {return base64(v.data(), v.size());}

}  // namespace factrio_http
