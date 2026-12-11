cmake_minimum_required(VERSION 3.16)
project(factrio_d435_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(realsense2 REQUIRED)

add_executable(factrio_d435_bridge_node src/main.cpp)
target_link_libraries(factrio_d435_bridge_node PRIVATE
  realsense2::realsense2
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${rosgraph_msgs_TARGETS}
  ${tf2_msgs_TARGETS}
)

install(TARGETS factrio_d435_bridge_node DESTINATION lib/${PROJECT_NAME})
ament_package()
