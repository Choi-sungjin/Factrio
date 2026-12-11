cmake_minimum_required(VERSION 3.20)
project(factrio_camera)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0)
pkg_check_modules(GST_APP REQUIRED IMPORTED_TARGET gstreamer-app-1.0)
pkg_check_modules(GST_VIDEO REQUIRED IMPORTED_TARGET gstreamer-video-1.0)
pkg_check_modules(GST_RTSP_SERVER REQUIRED IMPORTED_TARGET gstreamer-rtsp-server-1.0)

add_executable(rtsp_server src/server.cpp)
target_link_libraries(rtsp_server PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} Threads::Threads PkgConfig::GST
  PkgConfig::GST_APP PkgConfig::GST_VIDEO PkgConfig::GST_RTSP_SERVER)

add_executable(rtsp_client src/client.cpp)
target_link_libraries(rtsp_client PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} Threads::Threads PkgConfig::GST
  PkgConfig::GST_APP PkgConfig::GST_VIDEO)

install(TARGETS rtsp_server rtsp_client DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/pi_cam_bridge.py DESTINATION lib/${PROJECT_NAME} RENAME pi_cam_bridge)
install(PROGRAMS scripts/ros2_cam_compress.py DESTINATION lib/${PROJECT_NAME} RENAME ros2_cam_compress)
ament_package()
