#include <dynamixel_sdk/port_handler_linux.h>
#include <chrono>

// The Linux SDK uses CLOCK_REALTIME for packet elapsed time. WSL can step that
// clock during a transaction. Only the isolated virtual PTY process loads this.
double dynamixel::PortHandlerLinux::getCurrentTime() {
  return std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
