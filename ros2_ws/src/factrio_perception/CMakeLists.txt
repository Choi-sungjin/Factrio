cmake_minimum_required(VERSION 3.8)
project(factrio_perception)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(factrio_interfaces REQUIRED)

add_executable(rgbd_relay_node src/rgbd_relay_node.cpp)
target_link_libraries(rgbd_relay_node
  rclcpp::rclcpp
  message_filters::message_filters
  cv_bridge::cv_bridge
  ${OpenCV_LIBS}
  ${sensor_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})
install(TARGETS rgbd_relay_node DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
