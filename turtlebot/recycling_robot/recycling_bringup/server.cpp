#include "recycling_bringup/mock.hpp"
#include "recycling_safety/ros_robot.hpp"
#include <recycling_robot/srv/robot_tool.hpp>
#include <std_srvs/srv/set_bool.hpp>

int main(int argc, char **argv) {
  using namespace recycling;
  rclcpp::init(argc, argv);
  try {
    if (argc < 2)
      throw std::runtime_error("usage: tool_server CONFIG.json");
    auto config = configuration(argv[1]);
    Audit log(config.at("log_path"));
    auto node = std::make_shared<rclcpp::Node>("recycling_tool_server");
    node->set_parameter(rclcpp::Parameter("use_sim_time", config.value("use_sim_time", false)));
    std::unique_ptr<Backend> backend;
    if (config["backend"] == "mock")
      backend = std::make_unique<Mock>(config);
    else
      backend = std::make_unique<RosRobot>(*node, config);
    Registry registry(*backend);
    using Service = recycling_robot::srv::RobotTool;
    auto group = node->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    auto service = node->create_service<Service>(
        "recycling/tool",
        [&](const Service::Request::SharedPtr req, Service::Response::SharedPtr res) {
          Json result;
          try {
            log.write(
                "tool_call",
                {{"id", req->command_id}, {"name", req->name}, {"arguments", req->arguments_json}});
            if (is_motion(req->name) && std::abs(rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds() -
                                                 static_cast<long double>(req->issued_ns)) > 1e9L)
              throw std::runtime_error("expired command");
            result = registry.call(req->command_id, req->name, Json::parse(req->arguments_json));
            result["finished_ns"] = node->now().nanoseconds();
            log.write("tool_result", {{"id", req->command_id}, {"result", result}});
          } catch (const std::exception &e) {
            backend->stop();
            result = {{"success", false}, {"error", e.what()}, {"state", backend->status()}};
            try {
              log.write("tool_error", {{"id", req->command_id}, {"result", result}});
            } catch (const std::exception &log_error) {
              RCLCPP_ERROR(node->get_logger(), "%s", log_error.what());
            }
          }
          res->result_json = result.dump();
        },
        rclcpp::ServicesQoS(), group);
    using Emergency = std_srvs::srv::SetBool;
    auto estop = node->create_service<Emergency>(
        "recycling/emergency_stop",
        [&](const Emergency::Request::SharedPtr req, Emergency::Response::SharedPtr res) {
          if (auto *ros = dynamic_cast<RosRobot *>(backend.get()))
            ros->emergency(req->data);
          else
            dynamic_cast<Mock &>(*backend).emergency(req->data);
          res->success = true;
          res->message = req->data ? "latched" : "released";
        });
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions{}, 4);
    executor.add_node(node);
    executor.spin();
    if (rclcpp::ok())
      backend->stop();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
}
