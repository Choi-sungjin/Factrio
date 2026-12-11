cmake_minimum_required(VERSION 3.8)
project(factrio_perception)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2_ros REQUIRED)   # rgbd_relay_node packs the frame TF
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc calib3d)
find_package(OpenCV QUIET COMPONENTS objdetect aruco)
find_package(factrio_interfaces REQUIRED)

add_executable(rgbd_relay_node src/rgbd_relay_node.cpp)
target_link_libraries(rgbd_relay_node
  rclcpp::rclcpp
  message_filters::message_filters
  tf2_ros::tf2_ros
  cv_bridge::cv_bridge
  ${OpenCV_LIBS}
  ${sensor_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})

add_executable(pi_camera_relay_node src/pi_camera_relay_node.cpp)
target_link_libraries(pi_camera_relay_node
  rclcpp::rclcpp
  ${OpenCV_LIBS}
  ${sensor_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})

install(TARGETS rgbd_relay_node pi_camera_relay_node DESTINATION lib/${PROJECT_NAME})

# Floor-trash search (runs on the PC). Optional so the robot-side build (rgbd_relay only) needs nothing more.
find_package(Eigen3 QUIET)
find_package(tf2_eigen QUIET)
find_package(nav_msgs QUIET)
find_package(std_srvs QUIET)
find_package(visualization_msgs QUIET)
find_package(nlohmann_json QUIET)
if(Eigen3_FOUND AND tf2_ros_FOUND AND tf2_eigen_FOUND AND nav_msgs_FOUND AND std_srvs_FOUND AND
   visualization_msgs_FOUND AND nlohmann_json_FOUND)
  find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
  add_library(trash_detector src/trash_detector.cpp)
  target_include_directories(trash_detector PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  target_link_libraries(trash_detector PUBLIC Eigen3::Eigen ${OpenCV_LIBS})

  add_executable(trash_search_node src/trash_search_node.cpp)
  target_link_libraries(trash_search_node trash_detector rclcpp::rclcpp tf2_ros::tf2_ros tf2_eigen::tf2_eigen
    nlohmann_json::nlohmann_json
    ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${std_srvs_TARGETS} ${visualization_msgs_TARGETS} ${factrio_interfaces_TARGETS})
  add_executable(trash_detect_offline src/trash_detect_offline.cpp)
  target_link_libraries(trash_detect_offline trash_detector rclcpp::rclcpp nlohmann_json::nlohmann_json)
  install(TARGETS trash_detector trash_search_node trash_detect_offline
    ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION lib/${PROJECT_NAME})

  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_trash_detector test/test_trash_detector.cpp)
    target_link_libraries(test_trash_detector trash_detector)
  endif()
else()
  message(STATUS "factrio_perception: trash_search_node skipped (Eigen3/tf2_eigen/nav_msgs/... not found)")
endif()

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
