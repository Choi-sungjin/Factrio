#include "factrio_vla/http_client.hpp"

#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace factrio_vla
{
namespace
{

using Clock = std::chrono::steady_clock;

class Fd
{
public:
  explicit Fd(int fd) : fd_(fd) {}
  ~Fd() {if (fd_ >= 0) {::close(fd_);}}
  Fd(const Fd &) = delete;
  Fd & operator=(const Fd &) = delete;
  int get() const {return fd_;}

private:
  int fd_;
};

int remaining_ms(Clock::time_point deadline)
{
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
  if (ms <= 0) {throw std::runtime_error("추론 서버 응답 시간 초과");}
  return static_cast<int>(ms);
}

void wait_fd(int fd, short events, Clock::time_point deadline)
{
  for (;;) {
    pollfd p{fd, events, 0};
    const int r = ::poll(&p, 1, remaining_ms(deadline));
    if (r > 0) {return;}
    if (r == 0) {throw std::runtime_error("추론 서버 응답 시간 초과");}
    if (errno != EINTR) {throw std::runtime_error(std::string("poll 실패: ") + std::strerror(errno));}
  }
}

}  // namespace

HttpResponse http_request(
  const std::string & host, int port, const std::string & method, const std::string & path,
  const std::string & body, double timeout_s)
{
  const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<int>(timeout_s * 1000));
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo * res = nullptr;
  const int gai = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res);
  if (gai != 0) {throw std::runtime_error("서버 주소 해석 실패: " + host + " (" + gai_strerror(gai) + ")");}
  std::string last_error = "연결 실패";
  int sock = -1;
  for (addrinfo * a = res; a != nullptr && sock < 0; a = a->ai_next) {
    const int fd = ::socket(a->ai_family, a->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, a->ai_protocol);
    if (fd < 0) {continue;}
    if (::connect(fd, a->ai_addr, a->ai_addrlen) == 0 || errno == EINPROGRESS) {
      try {
        wait_fd(fd, POLLOUT, deadline);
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
  if (sock < 0) {
    throw std::runtime_error("추론 서버 " + host + ":" + std::to_string(port) + " 연결 실패: " + last_error);
  }
  Fd guard(sock);

  std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) +
    "\r\nConnection: close\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n";
  req += body;
  for (size_t sent = 0; sent < req.size(); ) {
    wait_fd(sock, POLLOUT, deadline);
    const ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) {continue;}
      throw std::runtime_error(std::string("요청 전송 실패: ") + std::strerror(errno));
    }
    sent += static_cast<size_t>(n);
  }

  std::string raw;
  char buf[16384];
  for (;;) {
    wait_fd(sock, POLLIN, deadline);
    const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
    if (n == 0) {break;}
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) {continue;}
      throw std::runtime_error(std::string("응답 수신 실패: ") + std::strerror(errno));
    }
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > (8u << 20)) {throw std::runtime_error("응답이 너무 큼");}
  }
  const size_t head_end = raw.find("\r\n\r\n");
  if (raw.rfind("HTTP/", 0) != 0 || head_end == std::string::npos) {throw std::runtime_error("HTTP 응답 형식 오류");}
  HttpResponse out;
  out.status = std::atoi(raw.c_str() + raw.find(' ') + 1);
  out.body = raw.substr(head_end + 4);
  return out;
}

std::string base64_encode(const std::vector<std::uint8_t> & data)
{
  static const char * t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((data.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < data.size(); i += 3) {
    const std::uint32_t v = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
    out += t[v >> 18 & 63];
    out += t[v >> 12 & 63];
    out += t[v >> 6 & 63];
    out += t[v & 63];
  }
  if (i < data.size()) {
    std::uint32_t v = data[i] << 16;
    if (i + 1 < data.size()) {v |= data[i + 1] << 8;}
    out += t[v >> 18 & 63];
    out += t[v >> 12 & 63];
    out += i + 1 < data.size() ? t[v >> 6 & 63] : '=';
    out += '=';
  }
  return out;
}

}  // namespace factrio_vla
