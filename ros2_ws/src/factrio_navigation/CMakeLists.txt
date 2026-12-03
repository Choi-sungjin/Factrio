cmake_minimum_required(VERSION 3.8)
project(factrio_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(factrio_interfaces REQUIRED)

add_executable(approach_controller_node src/approach_controller_node.cpp)
target_link_libraries(approach_controller_node
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})

add_executable(motor_accel_tuner_node src/motor_accel_tuner_node.cpp)
target_link_libraries(motor_accel_tuner_node
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS})

install(TARGETS approach_controller_node motor_accel_tuner_node DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config maps launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
