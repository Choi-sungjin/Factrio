#pragma once
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace recycling {
// Middleware plugins can print directly to fd 1. Reserve the original pipe for the protocol.
class StdoutChannel {
  FILE *output_;

public:
  StdoutChannel() {
    int fd = dup(STDOUT_FILENO);
    if (fd < 0)
      throw std::runtime_error("cannot duplicate protocol pipe");
    output_ = fdopen(fd, "wb");
    if (!output_) {
      close(fd);
      throw std::runtime_error("cannot open protocol pipe");
    }
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
      fclose(output_);
      throw std::runtime_error("cannot redirect diagnostics");
    }
  }
  ~StdoutChannel() { fclose(output_); }
  StdoutChannel(const StdoutChannel &) = delete;
  void send(std::string_view bytes) {
    if (fwrite(bytes.data(), 1, bytes.size(), output_) != bytes.size() || fflush(output_) != 0)
      throw std::runtime_error("protocol pipe closed");
  }
};
} // namespace recycling
