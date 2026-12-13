cmake_minimum_required(VERSION 3.8)
project(factrio_vla)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json REQUIRED)

include_directories(include)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/vla_policy_node.cpp)
  add_executable(vla_policy_node src/vla_policy_node.cpp src/http_client.cpp)
  target_link_libraries(vla_policy_node
    rclcpp::rclcpp
    rclcpp_action::rclcpp_action
    ${std_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${control_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${trajectory_msgs_TARGETS}
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS})
  install(TARGETS vla_policy_node RUNTIME DESTINATION lib/${PROJECT_NAME})
endif()

add_executable(vlm_planner_node src/vlm_planner_node.cpp src/http_client.cpp)
target_link_libraries(vlm_planner_node
  rclcpp::rclcpp
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  nlohmann_json::nlohmann_json
  ${OpenCV_LIBS})
install(TARGETS vlm_planner_node RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_vlm_decide test/test_vlm_decide.cpp)
endif()
ament_package()
