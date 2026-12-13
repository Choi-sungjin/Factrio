// PC 추론 서버(vla_server.py)용 최소 HTTP/1.1 클라이언트. PA18에는 libcurl 헤더가 없어 소켓으로 직접 보낸다.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace factrio_vla
{

struct HttpResponse
{
  int status = 0;
  std::string body;
};

// 연결부터 응답 끝까지 timeout_s 안에 끝나야 한다. 실패하면 std::runtime_error.
HttpResponse http_request(
  const std::string & host, int port, const std::string & method, const std::string & path,
  const std::string & body, double timeout_s);

std::string base64_encode(const std::vector<std::uint8_t> & data);

}  // namespace factrio_vla
