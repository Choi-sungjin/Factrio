cmake_minimum_required(VERSION 3.20)
project(factrio_camera LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(Threads REQUIRED)
find_package(JPEG REQUIRED)
find_package(ZLIB REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0)
pkg_check_modules(GST_APP REQUIRED IMPORTED_TARGET gstreamer-app-1.0)
pkg_check_modules(GST_VIDEO REQUIRED IMPORTED_TARGET gstreamer-video-1.0)
pkg_check_modules(GST_RTSP_SERVER REQUIRED IMPORTED_TARGET gstreamer-rtsp-server-1.0)
find_package(realsense2 QUIET)

add_executable(rtsp_server src/server.cpp)
target_link_libraries(rtsp_server PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} Threads::Threads PkgConfig::GST
  PkgConfig::GST_APP PkgConfig::GST_VIDEO PkgConfig::GST_RTSP_SERVER)

add_executable(rtsp_client src/client.cpp)
target_link_libraries(rtsp_client PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} Threads::Threads PkgConfig::GST
  PkgConfig::GST_APP PkgConfig::GST_VIDEO)

add_executable(pi_cam_bridge src/pi_cam_bridge.cpp)
target_link_libraries(pi_cam_bridge PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} Threads::Threads)

add_executable(ros2_cam_compress src/ros2_cam_compress.cpp)
target_link_libraries(ros2_cam_compress PRIVATE rclcpp::rclcpp ${sensor_msgs_TARGETS} JPEG::JPEG ZLIB::ZLIB)

set(CAMERA_TARGETS rtsp_server rtsp_client pi_cam_bridge ros2_cam_compress)

if(realsense2_FOUND)
  add_executable(d435_bridge src/d435_bridge.cpp)
  target_link_libraries(d435_bridge PRIVATE
    realsense2::realsense2
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS}
    ${geometry_msgs_TARGETS}
    ${rosgraph_msgs_TARGETS}
    ${tf2_msgs_TARGETS}
  )
  list(APPEND CAMERA_TARGETS d435_bridge)
else()
  message(STATUS "realsense2 not found; skipping d435_bridge target (Pi-only hardware node)")
endif()

install(TARGETS ${CAMERA_TARGETS} DESTINATION lib/${PROJECT_NAME})
ament_package()
