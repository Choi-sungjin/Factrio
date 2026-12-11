cmake_minimum_required(VERSION 3.16)
project(factrio_estop LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(lidar_estop src/lidar_estop.cpp)
target_link_libraries(lidar_estop PRIVATE
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${std_msgs_TARGETS}
)

install(TARGETS lidar_estop DESTINATION lib/${PROJECT_NAME})
ament_package()
