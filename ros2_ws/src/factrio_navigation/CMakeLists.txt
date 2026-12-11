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
# nav_trace_node is a PC-side tool; the robot (no Nav2 installed) builds only the base nodes.
find_package(nav2_msgs QUIET)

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

# Subscribe-only heading check: encoder vs IMU vs LiDAR scan alignment during in-place turns
add_executable(odom_imu_compare_node src/odom_imu_compare_node.cpp)
target_link_libraries(odom_imu_compare_node
  rclcpp::rclcpp
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS})

# Robot-local LiDAR bumper gate /cmd_vel -> diff_drive_controller (robot.launch.py bumper_guard:=true)
find_package(std_msgs REQUIRED)
add_executable(bumper_guard_node src/bumper_guard_node.cpp)
target_link_libraries(bumper_guard_node
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS})

install(TARGETS approach_controller_node motor_accel_tuner_node odom_imu_compare_node bumper_guard_node DESTINATION lib/${PROJECT_NAME})

if(nav2_msgs_FOUND)
  find_package(rcl_interfaces REQUIRED)
  find_package(action_msgs REQUIRED)
  find_package(tf2_ros REQUIRED)
  # Subscribe-only Nav2 run trace (goal / cmd_vel stages / collision monitor / Nav2 logs / pose)
  add_executable(nav_trace_node src/nav_trace_node.cpp)
  target_link_libraries(nav_trace_node
    rclcpp::rclcpp
    tf2_ros::tf2_ros
    ${geometry_msgs_TARGETS}
    ${rcl_interfaces_TARGETS}
    ${action_msgs_TARGETS}
    ${nav2_msgs_TARGETS})
  install(TARGETS nav_trace_node DESTINATION lib/${PROJECT_NAME})

  # Re-seeds AMCL's start pose with spread and runs nomotion updates while standing (navigation.launch.xml)
  find_package(std_srvs REQUIRED)
  add_executable(amcl_settle_node src/amcl_settle_node.cpp)
  target_link_libraries(amcl_settle_node
    rclcpp::rclcpp
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${std_srvs_TARGETS})
  install(TARGETS amcl_settle_node DESTINATION lib/${PROJECT_NAME})

  # /mission/hold gate between collision_monitor and /cmd_vel (navigation.launch.xml)
  find_package(std_msgs REQUIRED)
  add_executable(cmd_vel_hold_node src/cmd_vel_hold_node.cpp)
  target_link_libraries(cmd_vel_hold_node
    rclcpp::rclcpp
    ${geometry_msgs_TARGETS}
    ${std_msgs_TARGETS})
  install(TARGETS cmd_vel_hold_node DESTINATION lib/${PROJECT_NAME})

  # /scan minus own-body returns (< 0.12 m) for collision_monitor (navigation.launch.xml)
  add_executable(scan_range_filter_node src/scan_range_filter_node.cpp)
  target_link_libraries(scan_range_filter_node
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS})
  install(TARGETS scan_range_filter_node DESTINATION lib/${PROJECT_NAME})

  # RESET + STARTUP of a Nav2 lifecycle manager whose bringup aborted (navigation.launch.xml)
  add_executable(nav_startup_watchdog_node src/nav_startup_watchdog_node.cpp)
  target_link_libraries(nav_startup_watchdog_node
    rclcpp::rclcpp
    ${nav2_msgs_TARGETS}
    ${std_srvs_TARGETS})
  install(TARGETS nav_startup_watchdog_node DESTINATION lib/${PROJECT_NAME})
endif()

# Costmap layer for camera-marked floor trash (below the LiDAR plane). PC only, like Nav2 itself.
find_package(nav2_costmap_2d QUIET)
if(nav2_costmap_2d_FOUND)
  find_package(pluginlib REQUIRED)
  find_package(nav2_ros_common REQUIRED)
  find_package(tf2_geometry_msgs REQUIRED)
  add_library(trash_mark_layer SHARED src/trash_mark_layer.cpp)
  target_link_libraries(trash_mark_layer
    nav2_costmap_2d::nav2_costmap_2d_core
    nav2_ros_common::nav2_ros_common
    pluginlib::pluginlib
    tf2_geometry_msgs::tf2_geometry_msgs
    ${geometry_msgs_TARGETS}
    ${factrio_interfaces_TARGETS})
  install(TARGETS trash_mark_layer
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  pluginlib_export_plugin_description_file(nav2_costmap_2d trash_mark_layer_plugin.xml)
endif()

install(PROGRAMS scripts/save_map.sh DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config maps launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
