#pragma once
#include "recycling_interfaces/tools.hpp"
#include <rclcpp/rclcpp.hpp>
#include <recycling_robot/srv/robot_tool.hpp>
#include <random>
namespace recycling {
class ToolClient {
  using Service = recycling_robot::srv::RobotTool;
  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<Service>::SharedPtr client_;
  std::string prefix_ = std::to_string(std::random_device{}()) + "-" +
                        std::to_string(Clock::now().time_since_epoch().count()) + "-";
  uint64_t sequence_ = 0;

public:
  explicit ToolClient(const std::string &name)
      : node_(std::make_shared<rclcpp::Node>(name)),
        client_(node_->create_client<Service>("recycling/tool")) {}
  Json call(const std::string &name, const Json &args = Json::object(), std::string id = {}) {
    if (!client_->wait_for_service(5s))
      throw std::runtime_error("recycling/tool service unavailable");
    auto req = std::make_shared<Service::Request>();
    req->issued_ns = rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds();
    req->command_id = id.empty() ? prefix_ + std::to_string(++sequence_) : id;
    req->name = name;
    req->arguments_json = args.dump();
    auto future = client_->async_send_request(req);
    if (rclcpp::spin_until_future_complete(node_, future, 30s) != rclcpp::FutureReturnCode::SUCCESS) {
      client_->remove_pending_request(future);
      throw std::runtime_error("robot tool timeout");
    }
    return Json::parse(future.get()->result_json);
  }
  void halt() noexcept {
    try {
      call("stop");
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
    }
  }
};
} // namespace recycling
