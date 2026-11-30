#include "recycling_interfaces/client.hpp"
#include "recycling_interfaces/stdout_channel.hpp"

int main(int argc, char **argv) {
  using namespace recycling;
  StdoutChannel protocol;
  setenv("RCUTILS_LOGGING_USE_STDOUT", "0", 1);
  rclcpp::init(argc, argv);
  ToolClient client("recycling_mcp");
  const std::string session = std::to_string(Clock::now().time_since_epoch().count()) + "-";
  std::string line;
  bool initialized = false, ready = false;
  while (std::getline(std::cin, line)) {
    Json id = nullptr, reply = {{"jsonrpc", "2.0"}};
    int error = -32700;
    try {
      auto msg = Json::parse(line);
      error = -32600;
      if (!msg.is_object() || msg.value("jsonrpc", "") != "2.0" || !msg.contains("method") ||
          !msg["method"].is_string())
        throw std::runtime_error("invalid request");
      auto method = msg.at("method").get<std::string>();
      if (!msg.contains("id")) {
        if (method == "notifications/initialized" && initialized)
          ready = true;
        continue;
      }
      id = msg.at("id");
      auto p = msg.value("params", Json::object());
      if (method == "initialize") {
        initialized = true;
        ready = false;
        reply["result"] = {{"protocolVersion", "2025-11-25"},
                           {"capabilities", {{"tools", Json::object()}}},
                           {"serverInfo", {{"name", "recycling_robot"}, {"version", "0.1.0"}}}};
      } else if (method == "ping")
        reply["result"] = Json::object();
      else if (!ready)
        throw std::runtime_error("initialize session first");
      else if (method == "tools/list")
        reply["result"] = {{"tools", schemas(true)}};
      else if (method == "tools/call") {
        error = -32602;
        auto name = p.at("name").get<std::string>();
        if (name == "_observe")
          throw std::runtime_error("private tool");
        auto args = p.value("arguments", Json::object());
        auto result = client.call(name, args, session + id.dump());
        Json content = Json::array();
        if (result["success"] == true && (name == "get_rgb" || name == "get_depth")) {
          auto url = result["data"]["image_url"].get<std::string>();
          content.push_back({{"type", "image"},
                             {"mimeType", name == "get_rgb" ? "image/jpeg" : "image/png"},
                             {"data", url.substr(url.find(',') + 1)}});
        }
        content.push_back({{"type", "text"}, {"text", without_pixels(result).dump()}});
        reply["result"] = {{"content", content}, {"isError", !result.at("success").get<bool>()}};
      } else {
        error = -32601;
        throw std::runtime_error("method not found");
      }
    } catch (const std::exception &e) {
      reply["error"] = {{"code", error}, {"message", e.what()}};
    }
    reply["id"] = id;
    protocol.send(reply.dump() + "\n");
  }
  rclcpp::shutdown();
}
